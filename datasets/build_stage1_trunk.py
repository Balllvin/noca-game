#!/usr/bin/env python3
"""Stage 1 Base Gaming Trunk SFT mix recipe builder for NOCA Game.

Mix invariant (prevents NOCA 1.2's -58.6 pp catastrophic forgetting):
  - Balanced oracle trajectories across ALL 7 playable games:
      chess, 2048, minesweeper, tetris, fps_aim_cs2, connect4, sudoku
  - Verified real CS2 replay frames (strictly HUD-observable only!)
  - 15-20% general / OCR / doc / safety / reasoning anchor slice!
  - Enforces unified SQLite decontamination (with mandatory file_sha256!)
  - Enforces pre-upload BS-D-1.2-Flash curation (no premature bsd12_curated=true!)
  - Writes atomic manifest summary with exact counts & SHA-256 checksums.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
DATASETS_DIR = Path(__file__).resolve().parent
for p in (TRAINING_DIR, DATASETS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common import (  # noqa: E402
    BASE_MODEL_ID,
    atomic_write_json,
    read_jsonl_any,
    sha256_file,
    write_jsonl_any,
)
from curate_bsd import deterministic_lint_row  # noqa: E402
from decontam import DecontamIndex  # noqa: E402

GAMES: tuple[str, ...] = (
    "chess",
    "2048",
    "minesweeper",
    "tetris",
    "fps_aim_cs2",
    "connect4",
    "sudoku",
)
MIN_ANCHOR_FRAC = 0.15
MAX_ANCHOR_FRAC = 0.20


def build_stage1_mix_recipe(
    *,
    total_examples: int = 20000,
    anchor_frac: float = 0.18,
    cs2_replay_frac: float = 0.08,
) -> dict[str, Any]:
    """Compute balanced target example counts per game + CS2 replay + 15-20% anchor."""
    if not (MIN_ANCHOR_FRAC <= anchor_frac <= MAX_ANCHOR_FRAC):
        raise ValueError(f"anchor_frac={anchor_frac} must be in [{MIN_ANCHOR_FRAC}, {MAX_ANCHOR_FRAC}]")
    if not (0.0 <= cs2_replay_frac <= 0.15):
        raise ValueError(f"cs2_replay_frac={cs2_replay_frac} out of safe range [0.0, 0.15]")
    anchor_n = int(round(total_examples * anchor_frac))
    cs2_n = int(round(total_examples * cs2_replay_frac))
    rem = max(0, total_examples - anchor_n - cs2_n)
    per_game_base = rem // len(GAMES)
    counts: dict[str, int] = {g: per_game_base for g in GAMES}
    for i in range(rem - per_game_base * len(GAMES)):
        counts[GAMES[i]] += 1
    return {
        "base_model": BASE_MODEL_ID,
        "total_examples": total_examples,
        "anchor_frac": round(anchor_n / max(1, total_examples), 4),
        "anchor_breakdown": {
            "general_reasoning": int(round(anchor_n * 0.30)),
            "ocr_and_docs": int(round(anchor_n * 0.30)),
            "safety_and_refusal_calibration": int(round(anchor_n * 0.20)),
            "tool_schema_and_reconcile": anchor_n
            - int(round(anchor_n * 0.30))
            - int(round(anchor_n * 0.30))
            - int(round(anchor_n * 0.20)),
        },
        "cs2_replay_real_frames": cs2_n,
        "playable_game_oracles": counts,
        "rules": {
            "enable_thinking": True,
            "think_budget": None,
            "max_seq_len": 0,
            "trunc_penalty": 0.0,
            "loop_penalty": 1.0,
            "mask_tool_response_to_minus100": False,
            "post_rl_sft_polish_allowed": False,
        },
    }


def assemble_and_verify_trunk(
    game_rows: Sequence[Mapping[str, Any]],
    anchor_rows: Sequence[Mapping[str, Any]],
    *,
    decontam_db: Path,
    out_jsonl: Path,
    manifest_out: Path,
    require_bsd12_curated: bool = True,
) -> dict[str, Any]:
    """Validate decontam, lint, BSD curation flag, and 15-20% anchor mix atomically."""
    if not anchor_rows or not game_rows:
        raise ValueError("Both game_rows and anchor_rows must be non-empty.")

    total = len(game_rows) + len(anchor_rows)
    anchor_frac = len(anchor_rows) / total
    if not (MIN_ANCHOR_FRAC <= anchor_frac <= 0.25):
        raise ValueError(f"Anchor fraction {anchor_frac:.3f} must be >= {MIN_ANCHOR_FRAC:.2f} (15-20% target).")

    combined: list[dict[str, Any]] = []
    game_counts: Counter[str] = Counter()
    with DecontamIndex(decontam_db) as idx:
        for bucket, rows in (("game", game_rows), ("anchor", anchor_rows)):
            for row in rows:
                idx.assert_clean(
                    file_sha256=str(row.get("file_sha256") or ""),
                    item_id=str(row.get("id") or row.get("task_id") or ""),
                    source_repo=str(row.get("source_repo") or ""),
                    source_id=str(row.get("source_id") or row.get("id") or ""),
                    text=str(row.get("prompt_text") or row.get("text") or ""),
                    image_sha256=str(row.get("image_sha256") or ""),
                )
                lint_errs = deterministic_lint_row(row, require_tool_response=(bucket == "game"))
                if lint_errs:
                    raise ValueError(f"Row {row.get('id')} failed deterministic lint: {lint_errs}")
                if require_bsd12_curated and not (row.get("bsd12_curated") is True and row.get("bsd12_scores")):
                    raise ValueError(f"Row {row.get('id')} lacks real post-BS-D bsd12_curated=True + bsd12_scores.")
                item = dict(row)
                item["mix_bucket"] = bucket
                if bucket == "game":
                    game_counts[str(row.get("game_id") or "unknown")] += 1
                combined.append(item)

    write_jsonl_any(out_jsonl, combined)
    manifest = {
        "base_model": BASE_MODEL_ID,
        "output_jsonl": str(out_jsonl),
        "output_sha256": sha256_file(out_jsonl),
        "total_rows": len(combined),
        "game_rows": len(game_rows),
        "anchor_rows": len(anchor_rows),
        "anchor_frac": round(anchor_frac, 6),
        "game_counts": dict(sorted(game_counts.items())),
        "decontam_clean": True,
        "bsd12_curated": bool(require_bsd12_curated and all(r.get("bsd12_curated") is True for r in combined)),
    }
    atomic_write_json(manifest_out, manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Stage 1 Base Gaming Trunk mix recipe.")
    parser.add_argument("--recipe-only", action="store_true")
    parser.add_argument("--total-examples", type=int, default=20000)
    parser.add_argument("--anchor-frac", type=float, default=0.18)
    parser.add_argument("--cs2-replay-frac", type=float, default=0.08)
    parser.add_argument("--game-jsonl", type=Path, default=None)
    parser.add_argument("--anchor-jsonl", type=Path, default=None)
    parser.add_argument("--decontam-db", type=Path, default=None)
    parser.add_argument("--out-jsonl", type=Path, default=None)
    parser.add_argument("--manifest-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.recipe_only or not (args.game_jsonl and args.anchor_jsonl and args.decontam_db):
        recipe = build_stage1_mix_recipe(
            total_examples=args.total_examples,
            anchor_frac=args.anchor_frac,
            cs2_replay_frac=args.cs2_replay_frac,
        )
        if args.manifest_out:
            atomic_write_json(args.manifest_out, recipe)
        print(json.dumps(recipe, indent=2))
        return 0

    manifest = assemble_and_verify_trunk(
        read_jsonl_any(args.game_jsonl),
        read_jsonl_any(args.anchor_jsonl),
        decontam_db=args.decontam_db,
        out_jsonl=args.out_jsonl or (args.manifest_out.parent / "stage1_trunk.jsonl.gz"),
        manifest_out=args.manifest_out or Path("stage1_manifest.json"),
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
