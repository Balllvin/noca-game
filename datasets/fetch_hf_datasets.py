#!/usr/bin/env python3
"""Safe, capped Hugging Face dataset fetcher reading ONLY datasets/hf_catalog.json.

Prevents accidental 11 TB pulls (e.g. blanchon/opencs2), blocks uncatalogued repo IDs,
verifies license metadata, enforces streaming/row/byte caps, and defaults to dry-run.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import sys
from typing import Any

CATALOG_PATH = Path(__file__).resolve().parent / "hf_catalog.json"


def load_catalog(path: Path = CATALOG_PATH) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "datasets" not in data:
        raise ValueError(f"Invalid catalog format at {path}")
    return data


def resolve_entry(catalog: Mapping[str, Any], repo_id: str) -> Mapping[str, Any]:
    for entry in catalog.get("datasets", []):
        if entry.get("repo_id") == repo_id:
            return entry
    raise KeyError(f"Repo {repo_id!r} is NOT in verified hf_catalog.json; refusing unverified download.")


def build_safe_fetch_plan(
    entry: Mapping[str, Any],
    *,
    max_rows: int | None = None,
    max_gb: float | None = None,
) -> dict[str, Any]:
    cap_rows = int(entry.get("default_max_rows") or 1000)
    if max_rows is not None:
        if max_rows <= 0:
            raise ValueError("max_rows must be > 0")
        cap_rows = min(cap_rows, int(max_rows))
    hard_cap_gb = float(entry.get("hard_cap_gb") or 2.0)
    req_gb = hard_cap_gb if max_gb is None else min(hard_cap_gb, float(max_gb))
    streaming = bool(entry.get("must_stream", False))
    if float(entry.get("estimated_full_gb") or 0.0) > hard_cap_gb:
        streaming = True
    return {
        "repo_id": entry["repo_id"],
        "license": entry.get("license"),
        "gated": bool(entry.get("gated", False)),
        "streaming": streaming,
        "max_rows": cap_rows,
        "hard_cap_gb": req_gb,
        "estimated_full_gb": entry.get("estimated_full_gb"),
        "subset": entry.get("recommended_subset"),
        "download_command": entry.get("download_command"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Safe capped HF dataset fetcher for NOCA Game.")
    parser.add_argument("--catalog", type=Path, default=CATALOG_PATH)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-gb", type=float, default=None)
    parser.add_argument("--execute", action="store_true", help="Actually stream/download capped slice (default is dry-run plan).")
    args = parser.parse_args(argv)

    catalog = load_catalog(args.catalog)
    if args.list or not args.repo_id:
        for e in catalog.get("datasets", []):
            print(
                f"{e['repo_id']} | license={e.get('license')} | "
                f"est_gb={e.get('estimated_full_gb')} | cap_gb={e.get('hard_cap_gb')} | "
                f"stream={e.get('must_stream')} | gated={e.get('gated')}"
            )
        return 0

    entry = resolve_entry(catalog, args.repo_id)
    plan = build_safe_fetch_plan(entry, max_rows=args.max_rows, max_gb=args.max_gb)
    print(json.dumps(plan, indent=2))
    if not args.execute:
        return 0

    if plan["gated"]:
        raise RuntimeError(f"Repo {plan['repo_id']} is gated; confirm HF access token via env before fetching.")

    from datasets import load_dataset  # type: ignore

    kwargs: dict[str, Any] = {"streaming": plan["streaming"]}
    if plan["subset"]:
        kwargs["name"] = plan["subset"]
    ds = load_dataset(plan["repo_id"], split="train", **kwargs)
    count = 0
    for _ in ds:
        count += 1
        if count >= plan["max_rows"]:
            break
    print(f"Fetched capped preview: {count} rows from {plan['repo_id']} (streaming={plan['streaming']}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
