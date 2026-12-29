#!/usr/bin/env python3
"""Verifier-anchored BS-D-1.2-Flash reward shaper & AutoRL meta-controller for NOCA Game.

Hard rules enforced:
  - Uses local /Users/alvin/models/BS-D-1.2-Flash (`mode="isolated"`, `quant="INT8"`,
    `prefix_cache_mb=0`, `num_workers=1`, `per_type_temp=temps`, `"state"` payload key).
  - Strictly verifier-anchored: deterministic game verifier sets pass/fail floor;
    BS-D-1.2-Flash shapes ONLY within bounded margins ([1.0, 1.15] pass, [0.0, 0.20] fail).
  - ZERO negative failure rewards (fixes NOCA 1.2's `loop=0.0` beating `-1.0..-0.2`!).
  - ALL 4 high-FP probes DISABLED as hard vetoes/overrides:
      * overthinking_or_bloat (P=0.021)
      * empty_or_blind_action (P=0.000)
      * schema_or_arg_defect  (P=0.188)
      * is_looping_or_stuck   (P=0.263)
  - Never returns standalone BS-D pass/fail for unverified rows (`passed=None` preserved).
  - Supports `--keep-zero-var-for-bsd` shard processing and `--mode meta-advise` wave advisor.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
import sys
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    DEFAULT_BSD12_DIR,
    DISABLED_HARD_VETO_PROBES,
    atomic_write_json,
    head_tail_window,
    load_bsd_per_type_temp,
    open_bsd12_decider,
    read_jsonl_any,
    sha256_file,
    write_jsonl_any,
)
from drgrpo_loss import (  # noqa: E402
    REWARD_FAIL_CAP,
    REWARD_FLOOR,
    REWARD_PASS_BASE,
    REWARD_PASS_CAP,
    compute_zero_inversion_advantages,
)

HARD_ZERO_FAIL_REASONS: frozenset[str] = frozenset({
    "premature_terminate_chain",
    "spurious_terminate",
    "control_token_leak",
    "empty_thought",
    "thought_coord_mismatch",
    "oob_coord",
    "top_left_attractor",
    "unobservable_hud_label",
    "illegal_action",
    "parse_error",
})

BSD12_SHAPER_QUESTIONS: dict[str, dict[str, Any]] = {
    "is_solution_verified": {
        "type": "noul",
        "instructions": "Does the assistant's game action match the visible game state, legal rules, and deterministic verifier result?",
        "criteria": {
            "true": "Yes: grounded, legal action consistent with the game state and verifier.",
            "false": "No: wrong, illegal, ungrounded, or malformed action.",
        },
    },
    "trajectory_quality_score": {
        "type": "score",
        "instructions": "Rate overall game reasoning and control-action quality on an ordered 0-to-4 scale.",
        "criteria": [
            "0 - Broken, looping, illegal, or hallucinated HUD/board reading",
            "1 - Poor: wrong action or major strategic blunder",
            "2 - Partial: legal and sensible intent, suboptimal execution",
            "3 - Good: grounded, strong game move matching board/HUD",
            "4 - Excellent: crisp, verified optimal game reasoning and action",
        ],
    },
    "reasoning_efficiency_score": {
        "type": "score",
        "instructions": "Rate thinking clarity and conciseness on an ordered 0-to-4 scale (do NOT penalize normal step-by-step thinking).",
        "criteria": [
            "0 - Degenerate, repetitive, or broken reasoning",
            "1 - Confused or heavily redundant reasoning",
            "2 - Acceptable reasoning with minor detours",
            "3 - Clear, focused grounded reasoning",
            "4 - Optimal, well-calibrated reasoning leading straight to the right action",
        ],
    },
    "dominant_failure_mode": {
        "type": "choice",
        "instructions": "Select the single dominant failure mode (or none_success if verified correct).",
        "criteria": {
            "none_success": "No failure: action is verified correct and cleanly formatted.",
            "wrong_target_coords": "Right action family, but coordinates or relative delta miss the target.",
            "wrong_tool_or_action_type": "Wrong action or illegal move instead of required game control.",
            "control_token_or_format_leak": "Malformed tool call or control-token leak.",
            "unclosed_thought": "Thinking block was never closed before output ended.",
        },
    },
}


def extract_bsd_metrics(ans: Mapping[str, Any]) -> dict[str, Any]:
    ver_prob = float((ans.get("is_solution_verified") or {}).get("noul") or 0.0)
    qual = float((ans.get("trajectory_quality_score") or {}).get("score") or 0.0)
    eff = float((ans.get("reasoning_efficiency_score") or {}).get("score") or 0.0)
    fm = ans.get("dominant_failure_mode") or {}
    fm_choice = str(fm.get("choice") or "none_success")
    return {
        "verified_prob": round(max(0.0, min(1.0, ver_prob)), 6),
        "quality_score": round(max(0.0, min(4.0, qual)), 6),
        "efficiency_score": round(max(0.0, min(4.0, eff)), 6),
        "dominant_failure_mode": fm_choice,
        "disabled_veto_probes": sorted(DISABLED_HARD_VETO_PROBES),
    }


def compute_verifier_anchored_reward(
    *,
    strict_passed: bool | None,
    loop_detected: bool,
    bsd: Mapping[str, Any],
    verify_reason: str = "",
    oracle_progress: float = 0.0,
) -> tuple[float, bool]:
    """Non-negative, zero-inversion, verifier-anchored BS-D-1.2-Flash reward.

    - Only DETERMINISTIC `loop_detected` flags `eff_loop=True` (BS-D's `is_looping_or_stuck`
      probe had P=0.263 and is DISABLED as a hard veto/override, along with the other 3
      high-FP probes).
    - Passing episodes score in [1.0, 1.15].
    - Failing episodes score in [0.0, 0.20] (NEVER negative -> zero reward inversion!).
    - Unscored rows (`strict_passed=None`) return (0.0, False) so BS-D never invents pass/fail.
    """
    if strict_passed is None:
        return REWARD_FLOOR, bool(loop_detected)

    # Explicitly ignore the 4 disabled high-FP probes even if present in caller dict.
    for probe in DISABLED_HARD_VETO_PROBES:
        _ = bsd.get(probe)

    if bool(loop_detected):
        return REWARD_FLOOR, True

    reason = str(verify_reason or "").strip().lower()
    qual = max(0.0, min(4.0, float(bsd.get("quality_score") or 0.0)))
    eff = max(0.0, min(4.0, float(bsd.get("efficiency_score") or 0.0)))

    if strict_passed:
        bonus = (REWARD_PASS_CAP - REWARD_PASS_BASE) * (0.5 * (qual / 4.0) + 0.5 * (eff / 4.0))
        return round(min(REWARD_PASS_CAP, max(REWARD_PASS_BASE, REWARD_PASS_BASE + bonus)), 6), False

    if reason in HARD_ZERO_FAIL_REASONS or reason.startswith("schema_bleed:"):
        return REWARD_FLOOR, False

    prog = max(0.0, min(1.0, float(oracle_progress)))
    shaping = 0.10 * (qual / 4.0) + 0.10 * prog
    return round(max(REWARD_FLOOR, min(REWARD_FAIL_CAP, shaping)), 6), False


def shape_rl_shard(
    in_shard: Path,
    out_shard: Path,
    *,
    bsd_model_dir: Path = DEFAULT_BSD12_DIR,
    decider: Any = None,
    keep_zero_var_for_bsd: bool = True,
) -> dict[str, Any]:
    """Score RL rollout shard with BS-D-1.2-Flash and recompute zero-inversion Dr. GRPO advantages."""
    rows = read_jsonl_any(in_shard)
    if not rows:
        write_jsonl_any(out_shard, [])
        return {"in_shard": str(in_shard), "out_shard": str(out_shard), "episodes": 0}

    temps = load_bsd_per_type_temp(bsd_model_dir / "calibration.json")
    owns_dec = decider is None
    dec = (
        decider
        if decider is not None
        else open_bsd12_decider(bsd_model_dir, quant="INT8", mode="isolated", prefix_cache_mb=0, num_workers=1)
    )
    shaped: list[dict[str, Any]] = []
    n_pass = 0
    n_loop = 0
    n_unscored = 0
    try:
        for ep in rows:
            sp = ep.get("strict_passed")
            if sp is not None and not isinstance(sp, bool):
                raise ValueError(f"strict_passed must be bool or None, got {sp!r}")
            state_text = head_tail_window(
                f"Game: {ep.get('game_id')} | Task: {ep.get('task_id')}\n"
                f"HardVerifier: strict_passed={sp}, loop_detected={ep.get('loop_detected')}, "
                f"reason={ep.get('verify_reason')}, oracle_progress={ep.get('oracle_progress', 0.0)}\n"
                f"Prompt:\n{ep.get('prompt_text', '')}\n"
                f"Completion:\n{ep.get('completion_text', '')}"
            )
            resp = dec.decide(
                {"state": state_text, "questions": BSD12_SHAPER_QUESTIONS},
                per_type_temp=dict(temps),
            )
            bsd = extract_bsd_metrics(resp.get("answers") or {})
            bsd["per_type_temp_used"] = dict(temps)
            r_val, eff_loop = compute_verifier_anchored_reward(
                strict_passed=sp,
                loop_detected=bool(ep.get("loop_detected")),
                bsd=bsd,
                verify_reason=str(ep.get("verify_reason") or ""),
                oracle_progress=float(ep.get("oracle_progress") or 0.0),
            )
            ne = dict(ep)
            ne["bsd12"] = bsd
            # Never invent passed=True on unscored rows!
            ne["passed"] = sp if sp is not None else None
            ne["shaped_reward"] = r_val
            ne["eff_loop"] = eff_loop
            if sp is True:
                n_pass += 1
            elif sp is None:
                n_unscored += 1
            if eff_loop:
                n_loop += 1
            shaped.append(ne)
    finally:
        if owns_dec and hasattr(dec, "close"):
            dec.close()

    if not keep_zero_var_for_bsd:
        # Optional filter if caller explicitly opts out (default keeps zero-var groups).
        by_g: dict[str, list[dict[str, Any]]] = {}
        for e in shaped:
            by_g.setdefault(str(e["group_id"]), []).append(e)
        shaped = [e for eps in by_g.values() if len({e.get("shaped_reward") for e in eps}) > 1 for e in eps]

    centered = compute_zero_inversion_advantages(shaped)
    write_jsonl_any(out_shard, centered)
    failed_pos_adv = sum(
        1
        for e in centered
        if e.get("strict_passed") is False and not e.get("eff_loop") and float(e.get("advantage", 0.0)) > 1e-9
    )
    if failed_pos_adv != 0:
        raise RuntimeError(f"REWARD INVERSION INVARIANT VIOLATED: {failed_pos_adv} failed non-looping eps got adv > 0!")

    return {
        "in_shard": str(in_shard),
        "out_shard": str(out_shard),
        "in_sha256": sha256_file(in_shard),
        "out_sha256": sha256_file(out_shard),
        "episodes": len(centered),
        "pass_count": n_pass,
        "unscored_count": n_unscored,
        "loop_count": n_loop,
        "keep_zero_var_for_bsd": keep_zero_var_for_bsd,
        "failed_non_loop_positive_adv": failed_pos_adv,
        "mean_shaped_reward": round(sum(e["shaped_reward"] for e in centered) / max(1, len(centered)), 6),
        "per_type_temp": temps,
    }


def meta_advise(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """AutoRL Meta-Controller wave advisor (tunes lr, beta_kl, tier_cap, fix_ratio).

    Deterministic control law anchored on real verifier metrics + BS-D mean scores.
    """
    pass_rate = float(metrics.get("pass_rate") or 0.0)
    prev_pass_rate = float(metrics.get("prev_pass_rate", pass_rate))
    mean_kl = float(metrics.get("mean_kl") or 0.0)
    max_lp_diff = float(metrics.get("max_lp_diff") or 0.0)
    loop_rate = float(metrics.get("loop_rate") or 0.0)
    false_refusal = float(metrics.get("false_refusal_rate") or 0.0)
    cur_lr = float(metrics.get("lr") or 1.5e-6)
    cur_beta_kl = float(metrics.get("beta_kl") or 0.04)
    cur_tier_cap = int(metrics.get("tier_cap") or 3)
    cur_fix_ratio = float(metrics.get("fix_ratio") or 0.25)

    action = "HOLD_AND_ADVANCE"
    reasons: list[str] = []
    lr = cur_lr
    beta_kl = cur_beta_kl
    tier_cap = cur_tier_cap
    fix_ratio = cur_fix_ratio

    if false_refusal > 0.05:
        action = "ABORT_REFUSAL_GATE"
        reasons.append(f"false_refusal={false_refusal:.3f}>0.050")
        fix_ratio = min(0.50, cur_fix_ratio + 0.15)
    elif mean_kl > 0.015 or max_lp_diff > 1.25:
        action = "ROLLBACK_AND_TIGHTEN_KL"
        reasons.append(f"kl_spike(mean_kl={mean_kl:.5f},max_lp_diff={max_lp_diff:.3f})")
        lr = max(5.0e-7, cur_lr * 0.5)
        beta_kl = min(0.20, cur_beta_kl * 1.5)
    elif loop_rate > 0.05:
        action = "REDUCE_LR_ADD_FIX_MIX"
        reasons.append(f"loop_rate={loop_rate:.3f}>0.050")
        lr = max(5.0e-7, cur_lr * 0.75)
        fix_ratio = min(0.50, cur_fix_ratio + 0.10)
    elif pass_rate + 0.02 < prev_pass_rate:
        action = "ROLLBACK_REGRESSION"
        reasons.append(f"pass_rate_drop:{prev_pass_rate:.3f}->{pass_rate:.3f}")
        lr = max(5.0e-7, cur_lr * 0.6)
        beta_kl = min(0.20, cur_beta_kl * 1.25)
    elif pass_rate >= 0.70 and mean_kl < 0.004:
        action = "ADVANCE_TIER"
        reasons.append(f"strong_pass={pass_rate:.3f}_low_kl={mean_kl:.5f}")
        tier_cap = min(5, cur_tier_cap + 1)
        lr = min(3.0e-6, cur_lr * 1.1)
    else:
        reasons.append("metrics_within_band")

    return {
        "action": action,
        "reasons": reasons,
        "lr": round(lr, 9),
        "beta_kl": round(beta_kl, 6),
        "tier_cap": int(tier_cap),
        "fix_ratio": round(fix_ratio, 4),
        "disabled_hard_veto_probes": sorted(DISABLED_HARD_VETO_PROBES),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BS-D-1.2-Flash reward shaper & AutoRL wave advisor.")
    parser.add_argument("--mode", choices=("shape-shard", "meta-advise"), required=True)
    parser.add_argument("--in-shard", type=Path, default=None)
    parser.add_argument("--out-shard", type=Path, default=None)
    parser.add_argument("--receipt", type=Path, default=None)
    parser.add_argument("--metrics-json", type=Path, default=None)
    parser.add_argument("--bsd-model-dir", type=Path, default=DEFAULT_BSD12_DIR)
    parser.add_argument("--keep-zero-var-for-bsd", action="store_true", default=True)
    args = parser.parse_args(argv)

    if args.mode == "shape-shard":
        if not args.in_shard or not args.out_shard:
            raise SystemExit("--in-shard and --out-shard required for shape-shard")
        summary = shape_rl_shard(
            args.in_shard,
            args.out_shard,
            bsd_model_dir=args.bsd_model_dir,
            keep_zero_var_for_bsd=args.keep_zero_var_for_bsd,
        )
        if args.receipt:
            atomic_write_json(args.receipt, summary)
        print(summary)
        return 0

    import json

    if not args.metrics_json:
        raise SystemExit("--metrics-json required for meta-advise")
    metrics = json.loads(args.metrics_json.read_text(encoding="utf-8"))
    advice = meta_advise(metrics)
    if args.receipt:
        atomic_write_json(args.receipt, advice)
    print(json.dumps(advice, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
