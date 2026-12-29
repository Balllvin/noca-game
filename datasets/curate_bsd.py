#!/usr/bin/env python3
"""Real pre-upload BS-D-1.2-Flash curation pipeline for NOCA Game datasets.

Fixes EVERY NOCA 1.2 data curation bug documented in noca12_to_dory2_lessons.md:
  1. NEVER stamps `bsd12_curated=true` BEFORE BS-D-1.2-Flash actually executes and
     passes on the row! (Fixes Wave 1 CAD stamping True at :458 before scoring at :475.)
  2. Always invokes `Decider(..., mode="isolated", quant="INT8", prefix_cache_mb=0,
     num_workers=1)` and `decide(..., per_type_temp=temps)` with `"state"` payload key.
  3. Uses head+tail windowing (never `raw[:8000]`!).
  4. Disables the 4 high-FP probes as hard vetoes (`overthinking_or_bloat`,
     `empty_or_blind_action`, `schema_or_arg_defect`, `is_looping_or_stuck`).
  5. Deterministic hard gates run first:
     - reject unobservable HUD labels (`cs2_tiny` bug!)
     - reject `"do not think"` / thought-dilution boilerplate
     - enforce `<|tool_response>` present & balanced when tools are called
     - enforce ZERO `terminate` chaining
     - enforce max duplicate `<think>` string <= 2 per dataset
     - enforce genuine loop detection (`detect_repetition_loop`)
  6. Writes atomic manifest receipt with real dropped counts & SHA-256 checksums.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from common import (  # noqa: E402
    DEFAULT_BSD12_DIR,
    DISABLED_HARD_VETO_PROBES,
    atomic_write_json,
    check_tool_tag_balance,
    detect_repetition_loop,
    has_thought_dilution,
    has_unobservable_hud_label,
    head_tail_window,
    load_bsd_per_type_temp,
    open_bsd12_decider,
    read_jsonl_any,
    sha256_file,
    write_jsonl_any,
)

_THINK_RE = re.compile(r"<\|channel>thought\s*(.*?)\s*<channel\|>", re.DOTALL)

BSD12_CURATION_QUESTIONS: dict[str, dict[str, Any]] = {
    "trajectory_quality_score": {
        "type": "score",
        "instructions": "Rate overall reasoning and game-action quality on an ordered 0-to-4 scale.",
        "criteria": [
            "0 - Broken, looping, fabricated, or ungrounded",
            "1 - Poor: wrong move/action or ignores visible board/HUD state",
            "2 - Partial: plausible intent with suboptimal reasoning or minor flaw",
            "3 - Good: grounded, legal, clear game action",
            "4 - Excellent: crisp, verified optimal game reasoning and action",
        ],
    },
    "reasoning_efficiency_score": {
        "type": "score",
        "instructions": "Rate thinking clarity and efficiency on an ordered 0-to-4 scale.",
        "criteria": [
            "0 - Severely degraded, looping, or degenerate",
            "1 - Rambling or redundant reasoning",
            "2 - Acceptable reasoning with minor extra text",
            "3 - Clear, focused grounded reasoning",
            "4 - Crisp, well-calibrated reasoning straight to action",
        ],
    },
    "dominant_failure_mode": {
        "type": "choice",
        "instructions": "Select the single dominant failure mode (or none_success if clean and verifier-passed).",
        "criteria": {
            "none_success": "No failure: grounded, legal, verified clean trajectory.",
            "wrong_tool_or_action_type": "Wrong action family or illegal/nonsense control input.",
            "grounding_or_coord_suspect": "Action references ungrounded coordinates or unrendered HUD info.",
            "control_token_or_format_leak": "Malformed tags or control-token leakage.",
            "repeated_tool_loop": "Stuck in a repetitive action loop.",
        },
    },
}


def deterministic_lint_row(row: Mapping[str, Any], *, require_tool_response: bool = True) -> list[str]:
    """Run all deterministic pre-BS-D lint checks on a single row."""
    errors: list[str] = []
    # Reject premature bsd12_curated=true stamps without real score receipt!
    if row.get("bsd12_curated") is True and not row.get("bsd12_scores"):
        errors.append("premature_bsd12_curated_stamp")

    prompt = str(row.get("prompt_text") or row.get("prompt") or "")
    completion = str(row.get("completion_text") or row.get("assistant_text") or "")
    messages = row.get("messages")
    if isinstance(messages, list) and not prompt and not completion:
        prompt_parts = []
        comp_parts = []
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "")
            content = msg.get("content")
            text = content if isinstance(content, str) else " ".join(
                str(p.get("text") or "") for p in (content or []) if isinstance(p, Mapping) and p.get("type") == "text"
            )
            if role in ("system", "user"):
                prompt_parts.append(text)
            elif role in ("assistant", "tool"):
                comp_parts.append(text)
        prompt = "\n".join(prompt_parts)
        completion = "\n".join(comp_parts)

    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else row
    hud_err = has_unobservable_hud_label(prompt, completion, meta)
    if hud_err:
        errors.append(hud_err)

    dil_err = has_thought_dilution(prompt + "\n" + completion)
    if dil_err:
        errors.append(dil_err)

    if require_tool_response:
        errors.extend(check_tool_tag_balance(completion, require_tool_response_when_called=True))
    else:
        errors.extend(check_tool_tag_balance(completion, require_tool_response_when_called=False))

    is_loop, loop_why = detect_repetition_loop(completion)
    if is_loop:
        errors.append(f"repetition_loop:{loop_why}")

    return errors


def should_drop_by_bsd_scores(
    bsd_scores: Mapping[str, Any],
    *,
    strict_passed: bool | None = None,
    min_quality_unverified: float = 2.0,
) -> tuple[bool, list[str]]:
    """Verifier-anchored curation decision using BS-D-1.2-Flash.

    Strictly IGNORES the 4 disabled high-FP probes (`overthinking_or_bloat`,
    `empty_or_blind_action`, `schema_or_arg_defect`, `is_looping_or_stuck`).
    """
    reasons: list[str] = []
    # Hard invariant: never trust disabled high-FP probes as vetoes.
    for probe in DISABLED_HARD_VETO_PROBES:
        _ = bsd_scores.get(probe)  # Explicitly ignored for veto decisions.

    if strict_passed is False:
        reasons.append("deterministic_verifier_failed")
        return True, reasons

    qual = float(bsd_scores.get("quality_score") or 0.0)
    if strict_passed is None and qual < min_quality_unverified:
        reasons.append(f"bsd_low_quality:{qual:.3f}<{min_quality_unverified:.3f}")
        return True, reasons
    return False, reasons


def curate_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    decider: Any,
    per_type_temp: Mapping[str, float],
    require_tool_response: bool = True,
    max_duplicate_think: int = 2,
    min_quality_unverified: float = 2.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run deterministic lint FIRST, then real BS-D-1.2-Flash scoring, THEN stamp bsd12_curated=True."""
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    think_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()

    for row in rows:
        item = dict(row)
        # Explicitly clear any pre-stamped flag until curation completes!
        had_premature_stamp = item.get("bsd12_curated") is True and not item.get("bsd12_scores")
        det_errors = deterministic_lint_row(item, require_tool_response=require_tool_response)
        if had_premature_stamp:
            item["bsd12_curated"] = False
        if det_errors:
            item["bsd12_curated"] = False
            item["drop_reasons"] = det_errors
            for r in det_errors:
                reason_counts[r.split(":", 1)[0]] += 1
            dropped.append(item)
            continue

        completion = str(item.get("completion_text") or item.get("assistant_text") or "")
        tm = _THINK_RE.search(completion)
        if tm:
            th_norm = " ".join(tm.group(1).split())
            think_counts[th_norm] += 1
            if think_counts[th_norm] > max_duplicate_think:
                item["bsd12_curated"] = False
                item["drop_reasons"] = [f"duplicate_think_exceeded:{think_counts[th_norm]}>{max_duplicate_think}"]
                reason_counts["duplicate_think_exceeded"] += 1
                dropped.append(item)
                continue

        prompt = str(item.get("prompt_text") or item.get("prompt") or "")
        strict_passed = item.get("strict_passed")
        state_text = head_tail_window(
            f"Game: {item.get('game_id', 'unknown')} | ID: {item.get('id', 'unknown')}\n"
            f"HardVerifier: strict_passed={strict_passed}\n"
            f"Prompt:\n{prompt}\n"
            f"Completion:\n{completion}"
        )
        resp = decider.decide(
            {"state": state_text, "questions": BSD12_CURATION_QUESTIONS},
            per_type_temp=dict(per_type_temp),
        )
        ans = resp.get("answers") or {}
        fm = ans.get("dominant_failure_mode") or {}
        bsd_scores = {
            "quality_score": round(float((ans.get("trajectory_quality_score") or {}).get("score") or 0.0), 6),
            "efficiency_score": round(float((ans.get("reasoning_efficiency_score") or {}).get("score") or 0.0), 6),
            "dominant_failure_mode": str(fm.get("choice") or "none_success"),
            "per_type_temp_used": dict(per_type_temp),
            "disabled_veto_probes": sorted(DISABLED_HARD_VETO_PROBES),
        }
        drop_flag, bsd_reasons = should_drop_by_bsd_scores(
            bsd_scores,
            strict_passed=strict_passed if isinstance(strict_passed, bool) else None,
            min_quality_unverified=min_quality_unverified,
        )
        item["bsd12_scores"] = bsd_scores
        if drop_flag:
            item["bsd12_curated"] = False
            item["drop_reasons"] = bsd_reasons
            for r in bsd_reasons:
                reason_counts[r.split(":", 1)[0]] += 1
            dropped.append(item)
        else:
            # Stamp strictly AFTER BS-D-1.2-Flash has actually scored and accepted the row!
            item["bsd12_curated"] = True
            kept.append(item)

    report = {
        "input_rows": len(rows),
        "kept_rows": len(kept),
        "dropped_rows": len(dropped),
        "reason_counts": dict(sorted(reason_counts.items())),
        "bsd_config": {
            "mode": "isolated",
            "quant": "INT8",
            "prefix_cache_mb": 0,
            "num_workers": 1,
            "per_type_temp": dict(per_type_temp),
            "disabled_hard_veto_probes": sorted(DISABLED_HARD_VETO_PROBES),
        },
    }
    return kept, dropped, report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-upload BS-D-1.2-Flash curation for NOCA Game.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dropped-output", type=Path, default=None)
    parser.add_argument("--receipt", type=Path, default=None)
    parser.add_argument("--bsd-model-dir", type=Path, default=DEFAULT_BSD12_DIR)
    parser.add_argument("--no-require-tool-response", action="store_true")
    parser.add_argument("--min-quality-unverified", type=float, default=2.0)
    parser.add_argument("--lint-only", action="store_true", help="Run deterministic lint only (does NOT stamp bsd12_curated=true).")
    args = parser.parse_args(argv)

    rows = read_jsonl_any(args.input)
    if args.lint_only:
        bad = 0
        for row in rows:
            errs = deterministic_lint_row(row, require_tool_response=not args.no_require_tool_response)
            if errs:
                bad += 1
        print(f"lint_only: rows={len(rows)} failed={bad}")
        return 1 if bad > 0 else 0

    temps = load_bsd_per_type_temp(args.bsd_model_dir / "calibration.json")
    decider = open_bsd12_decider(
        args.bsd_model_dir,
        quant="INT8",
        mode="isolated",
        prefix_cache_mb=0,
        num_workers=1,
    )
    try:
        kept, dropped, report = curate_rows(
            rows,
            decider=decider,
            per_type_temp=temps,
            require_tool_response=not args.no_require_tool_response,
            min_quality_unverified=args.min_quality_unverified,
        )
    finally:
        if hasattr(decider, "close"):
            decider.close()

    write_jsonl_any(args.output, kept)
    if args.dropped_output:
        write_jsonl_any(args.dropped_output, dropped)
    report["input_sha256"] = sha256_file(args.input)
    report["output_sha256"] = sha256_file(args.output)
    if args.receipt:
        atomic_write_json(args.receipt, report)
    print(f"curate_bsd: kept={report['kept_rows']}/{report['input_rows']} dropped={report['dropped_rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
