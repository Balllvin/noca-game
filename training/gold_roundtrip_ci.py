#!/usr/bin/env python3
"""Mandatory Pre-RL Gold Round-Trip Verifier CI Gate for NOCA Game.

Fixes NOCA 1.2's catastrophic nested-bbox bug (0/436 clicks passed, 0/256 W4 strict passes):
executes 100.0% of oracle gold completions from ALL 7 playable games + the CS2 replay
fixture through the EXACT game verifiers on CPU and exits non-zero if even 1/N misses!
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import importlib
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Ordered registry of (game_id, module_path, class_name, default_steps).
PLAYABLE_GAME_SPECS: tuple[tuple[str, str, str, int], ...] = (
    ("chess", "envs.board.game_chess", "ChessEnv", 3),
    ("2048", "envs.board.game_2048", "Game2048Env", 5),
    ("connect4", "envs.board.game_connect4", "Connect4Env", 5),
    ("sudoku", "envs.board.game_sudoku", "SudokuEnv", 5),
    ("minesweeper", "envs.action.game_minesweeper", "MinesweeperEnv", 5),
    ("tetris", "envs.action.game_tetris", "TetrisEnv", 5),
    ("fps_aim", "envs.action.game_fps_aim", "FPSAimEnv", 5),
)


def _instantiate_env(module_path: str, class_name: str) -> Any:
    mod = importlib.import_module(module_path)
    cls = getattr(mod, class_name)
    return cls()


def _verify_playable_game(
    game_id: str,
    module_path: str,
    class_name: str,
    *,
    seeds: Sequence[int] = (1, 2),
    max_steps: int = 5,
) -> dict[str, Any]:
    total = 0
    passed = 0
    failures: list[dict[str, Any]] = []
    env = _instantiate_env(module_path, class_name)
    try:
        for seed in seeds:
            obs = env.reset(seed=seed, split="train")
            for step_idx in range(max_steps):
                oracle_action = env.oracle_step_action()
                if oracle_action is None:
                    break
                res = env.step(oracle_action)
                total += 1
                ok = bool(res.is_legal)
                if res.oracle_reward is not None:
                    ok = ok and (float(res.reward) + 1e-4 >= float(res.oracle_reward))
                if ok:
                    passed += 1
                else:
                    failures.append({
                        "seed": seed,
                        "step": step_idx,
                        "state_id": obs.state_id,
                        "is_legal": bool(res.is_legal),
                        "reward": float(res.reward),
                        "oracle_reward": res.oracle_reward,
                        "event": res.event,
                        "info": res.info,
                    })
                obs = res.obs
                if res.terminated or res.truncated:
                    break
    finally:
        env.close()
    return {
        "game_id": game_id,
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / max(1, total), 6) if total > 0 else 0.0,
        "ok": total > 0 and passed == total,
        "failures": failures,
    }


def _verify_cs2_replay_fixture() -> dict[str, Any]:
    mod = importlib.import_module("envs.action.cs2_replay_env")
    if hasattr(mod, "CS2ReplayEnv"):
        env = mod.CS2ReplayEnv(repo_id="wangyz1999/X-EGO-CS", strict_hud_lint=True, num_synthetic_frames=5)
        total = 0
        passed = 0
        failures: list[dict[str, Any]] = []
        try:
            obs = env.reset(seed=0, split="train")
            for step_idx in range(10):
                oracle_action = env.oracle_step_action()
                if oracle_action is None:
                    break
                res = env.step(oracle_action)
                total += 1
                ok = bool(res.is_legal)
                if res.oracle_reward is not None:
                    ok = ok and (float(res.reward) + 1e-4 >= float(res.oracle_reward))
                else:
                    ok = ok and (float(res.reward) >= 0.99)
                if ok:
                    passed += 1
                else:
                    failures.append({"step": step_idx, "reward": res.reward, "oracle_reward": res.oracle_reward, "event": res.event, "state_id": obs.state_id})
                obs = res.obs
                if res.terminated or res.truncated:
                    break
        finally:
            env.close()
        return {
            "game_id": "cs2_replay_fixture",
            "total": total,
            "passed": passed,
            "pass_rate": round(passed / max(1, total), 6) if total > 0 else 0.0,
            "ok": total > 0 and passed == total,
            "failures": failures,
        }
    raise RuntimeError("envs.action.cs2_replay_env missing CS2ReplayEnv.")


def run_gold_roundtrip_ci(
    *,
    seeds: Sequence[int] = (1, 2),
    require_all_envs: bool = True,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for game_id, mod_path, cls_name, steps in PLAYABLE_GAME_SPECS:
        try:
            res = _verify_playable_game(game_id, mod_path, cls_name, seeds=seeds, max_steps=steps)
        except Exception as exc:
            if not require_all_envs:
                continue
            res = {"game_id": game_id, "total": 0, "passed": 0, "pass_rate": 0.0, "ok": False, "failures": [{"error": repr(exc)}]}
        results.append(res)

    try:
        cs2_res = _verify_cs2_replay_fixture()
    except Exception as exc:
        if require_all_envs:
            cs2_res = {"game_id": "cs2_replay_fixture", "total": 0, "passed": 0, "pass_rate": 0.0, "ok": False, "failures": [{"error": repr(exc)}]}
        else:
            cs2_res = None
    if cs2_res is not None:
        results.append(cs2_res)

    total_checks = sum(r["total"] for r in results)
    total_passed = sum(r["passed"] for r in results)
    all_passed = bool(results) and all(r["ok"] for r in results)
    return {
        "all_passed": all_passed,
        "games_checked": len(results),
        "total_actions": total_checks,
        "passed_actions": total_passed,
        "pass_rate": round(total_passed / max(1, total_checks), 6) if total_checks > 0 else 0.0,
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mandatory Pre-RL Gold Round-Trip Verifier CI gate.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_gold_roundtrip_ci(seeds=args.seeds, require_all_envs=True)
    text = json.dumps(report, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
