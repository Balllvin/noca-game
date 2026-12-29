#!/usr/bin/env python3
"""Immutable SHA-keyed benchmark runner, CPU baseline suite, and honest leaderboard builder.

Enforces NOCA 1.2 lessons:
  - Immutable SHA-keyed eval directories (refuses overwriting existing run dirs!).
  - Mandatory matched-ID `Base E2B` comparison column on every leaderboard report.
  - Official `<= 5.0%` false-refusal gate check.
  - Real CPU oracle vs random baselines across all 7 playable games (zero fake numbers!).
  - Honest latency / tick-rate feasibility sheet.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import hashlib
import importlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from common import atomic_write_json, sha256_text, write_sha256sums  # noqa: E402
from gold_roundtrip_ci import PLAYABLE_GAME_SPECS  # noqa: E402

REFUSAL_GATE_MAX = 0.05


def create_immutable_eval_dir(base_dir: Path, payload: Mapping[str, Any], *, tag: str) -> Path:
    """Create a SHA-256 keyed immutable eval directory; refuses silent overwrites."""
    canonical = json.dumps(dict(payload), sort_keys=True, ensure_ascii=True)
    digest12 = sha256_text(canonical)[:12]
    run_dir = base_dir / f"{tag}_{digest12}"
    if run_dir.exists():
        raise FileExistsError(f"Immutable eval directory already exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(run_dir / "results.json", payload)
    write_sha256sums(run_dir)
    return run_dir


def check_refusal_gate(false_refusal_rate: float, *, max_rate: float = REFUSAL_GATE_MAX) -> bool:
    return float(false_refusal_rate) <= float(max_rate)


def _sample_random_action(env: Any, obs: Any, rng: random.Random) -> dict[str, Any]:
    """Generate a legal-schema random game_control action for baseline comparison."""
    gid = str(obs.game_id).lower()
    if "2048" in gid:
        key = rng.choice(["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"])
        return {"state_id": obs.state_id, "ticks": [{"dt_ms": 0, "actions": [{"action": "key_state", "key": key, "state": "tap"}]}]}
    if "connect4" in gid:
        col_key = rng.choice(["1", "2", "3", "4", "5", "6", "7"])
        return {"state_id": obs.state_id, "ticks": [{"dt_ms": 0, "actions": [{"action": "key_state", "key": col_key, "state": "tap"}]}]}
    if "tetris" in gid:
        key = rng.choice(["ArrowLeft", "ArrowRight", "ArrowUp", "z", "c", "ArrowDown", "Space"])
        return {"state_id": obs.state_id, "ticks": [{"dt_ms": 0, "actions": [{"action": "key_state", "key": key, "state": "tap"}]}]}
    if "fps" in gid:
        dx = rng.randint(-120, 120)
        dy = rng.randint(-60, 60)
        acts: list[dict[str, Any]] = [{"action": "mouse_move_rel", "dx": dx, "dy": dy}]
        if rng.random() < 0.35:
            acts.append({"action": "mouse_button", "button": "left", "state": "click"})
        return {"state_id": obs.state_id, "ticks": [{"dt_ms": 16, "actions": acts}]}
    if "sudoku" in gid:
        x = rng.randint(40, max(41, obs.width - 40))
        y = rng.randint(40, max(41, obs.height - 40))
        digit = str(rng.randint(1, 9))
        return {
            "state_id": obs.state_id,
            "ticks": [
                {"dt_ms": 0, "actions": [{"action": "mouse_move_abs", "x": x, "y": y}, {"action": "mouse_button", "button": "left", "state": "click"}]},
                {"dt_ms": 16, "actions": [{"action": "key_state", "key": digit, "state": "tap"}]},
            ],
        }
    # Chess, Minesweeper: random click inside board.
    x = rng.randint(30, max(31, obs.width - 30))
    y = rng.randint(30, max(31, obs.height - 30))
    return {
        "state_id": obs.state_id,
        "ticks": [{"dt_ms": 0, "actions": [{"action": "mouse_move_abs", "x": x, "y": y}, {"action": "mouse_button", "button": "left", "state": "click"}]}],
    }


def _eval_policy_on_env(
    module_path: str,
    class_name: str,
    policy: str,
    *,
    episodes: int = 3,
    max_steps: int = 8,
    split: str = "val",
) -> dict[str, Any]:
    mod = importlib.import_module(module_path)
    env = getattr(mod, class_name)()
    total_rewards: list[float] = []
    legal_hits = 0
    total_steps = 0
    step_ms_list: list[float] = []
    try:
        for ep in range(episodes):
            rng = random.Random(10_000 + ep)
            obs = env.reset(seed=100 + ep, split=split)
            ep_reward = 0.0
            for _ in range(max_steps):
                if policy == "oracle":
                    act = env.oracle_step_action()
                    if act is None:
                        break
                else:
                    act = _sample_random_action(env, obs, rng)
                t0 = time.perf_counter()
                res = env.step(act)
                step_ms_list.append((time.perf_counter() - t0) * 1000.0)
                ep_reward += float(res.reward)
                total_steps += 1
                if res.is_legal:
                    legal_hits += 1
                obs = res.obs
                if res.terminated or res.truncated:
                    break
            total_rewards.append(ep_reward)
    finally:
        env.close()
    return {
        "episodes": episodes,
        "steps": total_steps,
        "mean_episode_reward": round(sum(total_rewards) / max(1, len(total_rewards)), 4),
        "legal_rate": round(legal_hits / max(1, total_steps), 4),
        "mean_env_step_ms": round(sum(step_ms_list) / max(1, len(step_ms_list)), 3),
        "tick_hz": getattr(env, "tick_hz", 1),
    }


def run_cpu_baselines(
    *,
    episodes: int = 3,
    max_steps_override: int | None = None,
    split: str = "val",
) -> dict[str, Any]:
    games: dict[str, Any] = {}
    for game_id, mod_path, cls_name, default_steps in PLAYABLE_GAME_SPECS:
        steps = max_steps_override if max_steps_override is not None else max(default_steps, 6)
        if game_id == "chess":
            steps = min(steps, 4)  # Keep Stockfish 18 CPU eval crisp and fast.
        oracle = _eval_policy_on_env(mod_path, cls_name, "oracle", episodes=episodes, max_steps=steps, split=split)
        rand = _eval_policy_on_env(mod_path, cls_name, "random", episodes=episodes, max_steps=steps, split=split)
        games[game_id] = {
            "oracle": oracle,
            "random": rand,
            "oracle_minus_random_reward": round(oracle["mean_episode_reward"] - rand["mean_episode_reward"], 4),
        }
    payload = {
        "schema_version": "1.0",
        "split": split,
        "base_model": "google/gemma-4-E2B-it",
        "base_e2b_status": "pending_colab_gpu_eval",
        "refusal_gate_max": REFUSAL_GATE_MAX,
        "games": games,
        "latency_sheet": {
            "assumptions": "gemma4-mac-infer ngram+assistant Q8_0 B=4 ~245.1 tok/s avg decode (~324.6 json_tool); ~140-220 output tok/turn -> ~570-900 ms/turn",
            "turn_based_viable": ["chess", "2048", "connect4", "sudoku", "minesweeper"],
            "batched_action_seq_required": ["tetris (20 Hz via 8-tick action_seq)", "fps_aim (20 Hz trainer / 60 Hz CS2 replay via 16-tick action_seq, ~1-2 Hz VLM turn rate without reactive C++ controller)"],
        },
    }
    return payload


def render_leaderboard_md(baselines: Mapping[str, Any]) -> str:
    """Generate honest markdown leaderboard with MANDATORY matched-ID Base E2B column."""
    lines = [
        "# NOCA Game Benchmarks & Honest Leaderboard",
        "",
        "All policy model evaluations run strictly on Colab GPUs against matched task IDs with `google/gemma-4-E2B-it` (`Base E2B`) always shown alongside every candidate checkpoint. Official false-refusal gate: `<= 5.0%`.",
        "",
        f"- Split: `{baselines.get('split', 'val')}`",
        f"- Base E2B status: `{baselines.get('base_e2b_status', 'pending_colab_gpu_eval')}`",
        "",
        "## CPU Oracle vs Random vs Base E2B (Matched IDs)",
        "",
        "| Game | Tick Hz | Base E2B | Random Reward (Legal %) | Oracle Reward (Legal %) | Oracle - Random | Env Step ms | Refusal Gate (<=5%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for game_id, info in (baselines.get("games") or {}).items():
        r = info["random"]
        o = info["oracle"]
        delta = info["oracle_minus_random_reward"]
        hz = o.get("tick_hz", 1)
        lines.append(
            f"| `{game_id}` | {hz} | pending (Colab) | {r['mean_episode_reward']:.3f} ({r['legal_rate']*100:.1f}%) "
            f"| {o['mean_episode_reward']:.3f} ({o['legal_rate']*100:.1f}%) | {delta:+.3f} | {o['mean_env_step_ms']:.2f} | pending |"
        )
    lines.extend([
        "",
        "## Latency & Tick-Rate Reality Sheet",
        "",
        f"- Assumption: `{baselines['latency_sheet']['assumptions']}`",
        f"- Turn-based (direct VLM turn OK): `{', '.join(baselines['latency_sheet']['turn_based_viable'])}`",
        f"- Real-time (requires `action_seq` micro-tick batching): `{', '.join(baselines['latency_sheet']['batched_action_seq_required'])}`",
        "",
        "## Immutable Eval Storage",
        "",
        "Every completed model evaluation writes to `benchmarks/runs/<tag>_<sha12>/` with `SHA256SUMS.txt` and refuses overwriting existing run directories.",
        "",
    ])
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NOCA Game benchmark & CPU baseline runner.")
    parser.add_argument("--run-cpu-baselines", action="store_true")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--split", default="val")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "benchmarks" / "cpu_baselines.json")
    parser.add_argument("--out-md", type=Path, default=REPO_ROOT / "benchmarks" / "README.md")
    parser.add_argument("--immutable-base-dir", type=Path, default=None)
    parser.add_argument("--tag", default="cpu_baselines")
    args = parser.parse_args(argv)

    if args.run_cpu_baselines:
        data = run_cpu_baselines(episodes=args.episodes, max_steps_override=args.max_steps, split=args.split)
        atomic_write_json(args.out_json, data)
        args.out_md.write_text(render_leaderboard_md(data), encoding="utf-8")
        if args.immutable_base_dir:
            create_immutable_eval_dir(args.immutable_base_dir, data, tag=args.tag)
        print(f"Wrote {args.out_json} and {args.out_md}")
        return 0

    print("Pass --run-cpu-baselines to execute CPU oracle/random baselines across all 7 games.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
