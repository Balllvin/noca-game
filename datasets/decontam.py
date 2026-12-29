#!/usr/bin/env python3
"""Unified SQLite decontamination index for NOCA Game datasets.

Fixes ALL NOCA 1.2 decontam bugs documented in noca12_to_dory2_lessons.md:
  1. Mandatory `file_sha256` enforcement on ALL callers (empty/missing raises ValueError
     unless explicitly passed `allow_missing_sha=False` — default strictly enforces!).
  2. Fixed task-name denylist predicate (replaces NOCA 1.2's impossible dead code
     `"autocad-bench" in source_id and source_id in {"task-001", ...}`).
  3. Unified SQLite index (`decontam_index.sqlite`) checking:
     - exact `file_sha256` (content + metadata file hashes)
     - exact `image_sha256` (frame leakage)
     - `sealed_eval` IDs and `holdout` IDs
     - 8-word core shingles and 12-word global shingles
     - normalized text exact hash
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

WORD_RE = re.compile(r"[a-z0-9_]+")
DEFAULT_DENYLIST_REPOS: frozenset[str] = frozenset({
    "autocad-bench",
    "autocad-bench-tasks",
})


def normalize_words(text: str) -> list[str]:
    return WORD_RE.findall((text or "").lower())


def text_sha256(text: str) -> str:
    norm = " ".join(normalize_words(text))
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def word_shingles(text: str, k: int) -> set[str]:
    words = normalize_words(text)
    if len(words) < k:
        return set()
    return {
        hashlib.sha1(" ".join(words[i : i + k]).encode("utf-8")).hexdigest()
        for i in range(len(words) - k + 1)
    }


def is_denylisted_task(
    *,
    source_repo: str = "",
    source_id: str = "",
    text: str = "",
    denied_task_names: set[str] | frozenset[str] = frozenset(),
    denied_repos: set[str] | frozenset[str] = DEFAULT_DENYLIST_REPOS,
) -> str | None:
    """Fixed denylist predicate (no impossible `"autocad-bench" in source_id and ...` bug!)."""
    repo_l = (source_repo or "").strip().lower()
    sid_l = (source_id or "").strip().lower()
    txt_l = (text or "").lower()
    for bad_repo in denied_repos:
        br = bad_repo.lower()
        if br and (br in repo_l or br in txt_l):
            return f"denied_repo:{br}"
    if sid_l:
        norm_denied = {t.strip().lower() for t in denied_task_names}
        # Direct match OR repo::task_id suffix match — actually catches "task-001"!
        if sid_l in norm_denied:
            return f"denied_task:{sid_l}"
        if "::" in sid_l and sid_l.split("::", 1)[1] in norm_denied:
            return f"denied_task:{sid_l}"
    return None


@dataclass(frozen=True)
class DecontamHit:
    reason: str
    matched_value: str
    origin: str


class DecontamIndex:
    """SQLite-backed unified decontamination index across sealed_eval/holdout/denylist."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS file_hashes (
                sha256 TEXT PRIMARY KEY,
                origin TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS image_hashes (
                sha256 TEXT PRIMARY KEY,
                origin TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sealed_ids (
                item_id TEXT PRIMARY KEY,
                split TEXT NOT NULL,
                origin TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS denied_tasks (
                task_name TEXT PRIMARY KEY,
                origin TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS text_hashes (
                sha256 TEXT PRIMARY KEY,
                origin TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS shingles (
                k INTEGER NOT NULL,
                shingle_hash TEXT NOT NULL,
                origin TEXT NOT NULL,
                PRIMARY KEY (k, shingle_hash)
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "DecontamIndex":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def add_sealed_entry(
        self,
        *,
        item_id: str,
        file_sha256: str,
        text: str = "",
        image_sha256: str = "",
        split: str = "sealed_eval",
        origin: str = "sealed_eval",
        register_shingles: bool = True,
    ) -> None:
        if not file_sha256 or len(file_sha256.strip()) < 16:
            raise ValueError(f"add_sealed_entry requires real file_sha256 (item_id={item_id!r}).")
        cur = self.conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO file_hashes(sha256, origin) VALUES (?, ?)",
            (file_sha256.strip().lower(), origin),
        )
        if item_id:
            cur.execute(
                "INSERT OR REPLACE INTO sealed_ids(item_id, split, origin) VALUES (?, ?, ?)",
                (str(item_id).strip().lower(), split, origin),
            )
        if image_sha256:
            cur.execute(
                "INSERT OR REPLACE INTO image_hashes(sha256, origin) VALUES (?, ?)",
                (image_sha256.strip().lower(), origin),
            )
        if text:
            cur.execute(
                "INSERT OR REPLACE INTO text_hashes(sha256, origin) VALUES (?, ?)",
                (text_sha256(text), origin),
            )
            if register_shingles:
                for k in (8, 12):
                    for sh in word_shingles(text, k):
                        cur.execute(
                            "INSERT OR IGNORE INTO shingles(k, shingle_hash, origin) VALUES (?, ?, ?)",
                            (k, sh, origin),
                        )
        self.conn.commit()

    def add_denylist_json(self, path: Path | str, *, origin: str = "denylist") -> int:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        count = 0
        cur = self.conn.cursor()
        for t in raw.get("task_names", []):
            tn = str(t).strip().lower()
            if tn:
                cur.execute("INSERT OR REPLACE INTO denied_tasks(task_name, origin) VALUES (?, ?)", (tn, origin))
                count += 1
        for key in ("gold_sha256", "reference_sha256", "file_sha256"):
            for h in raw.get(key, []):
                hv = str(h).strip().lower()
                if hv:
                    cur.execute("INSERT OR REPLACE INTO file_hashes(sha256, origin) VALUES (?, ?)", (hv, origin))
                    count += 1
        self.conn.commit()
        return count

    def _denied_task_names(self) -> set[str]:
        rows = self.conn.execute("SELECT task_name FROM denied_tasks").fetchall()
        return {r[0] for r in rows}

    def check_candidate(
        self,
        *,
        file_sha256: str,
        item_id: str = "",
        source_repo: str = "",
        source_id: str = "",
        text: str = "",
        image_sha256: str = "",
        check_core_8gram: bool = True,
        check_global_12gram: bool = True,
    ) -> list[DecontamHit]:
        """Validate a candidate training record.

        MANDATORY `file_sha256`: raises ValueError if omitted or empty (fixes NOCA 1.2
        where 0/12 callers passed `file_sha256`!).
        """
        fsha = str(file_sha256 or "").strip().lower()
        if not fsha or len(fsha) < 16:
            raise ValueError(
                "file_sha256 is MANDATORY on all decontam callers "
                "(fixes NOCA 1.2 bug where 0/12 callers passed file_sha256)."
            )

        hits: list[DecontamHit] = []
        cur = self.conn.cursor()

        row = cur.execute("SELECT origin FROM file_hashes WHERE sha256 = ?", (fsha,)).fetchone()
        if row:
            hits.append(DecontamHit("duplicate_file_sha256", fsha, row[0]))

        if image_sha256:
            isha = image_sha256.strip().lower()
            row = cur.execute("SELECT origin FROM image_hashes WHERE sha256 = ?", (isha,)).fetchone()
            if row:
                hits.append(DecontamHit("duplicate_image_sha256", isha, row[0]))

        for cand_id in (item_id, source_id):
            cid = str(cand_id or "").strip().lower()
            if cid:
                row = cur.execute("SELECT split, origin FROM sealed_ids WHERE item_id = ?", (cid,)).fetchone()
                if row:
                    hits.append(DecontamHit(f"sealed_id_overlap:{row[0]}", cid, row[1]))

        denied_reason = is_denylisted_task(
            source_repo=source_repo,
            source_id=source_id or item_id,
            text=text,
            denied_task_names=self._denied_task_names(),
        )
        if denied_reason:
            hits.append(DecontamHit(denied_reason, source_id or source_repo, "denylist"))

        if text:
            tsha = text_sha256(text)
            row = cur.execute("SELECT origin FROM text_hashes WHERE sha256 = ?", (tsha,)).fetchone()
            if row:
                hits.append(DecontamHit("exact_text_overlap", tsha, row[0]))

            for k, enabled in ((8, check_core_8gram), (12, check_global_12gram)):
                if not enabled:
                    continue
                shs = word_shingles(text, k)
                if not shs:
                    continue
                for sh in shs:
                    row = cur.execute(
                        "SELECT origin FROM shingles WHERE k = ? AND shingle_hash = ?",
                        (k, sh),
                    ).fetchone()
                    if row:
                        hits.append(DecontamHit(f"shingle_{k}gram_overlap", sh, row[0]))
                        break
        return hits

    def assert_clean(self, **kwargs: Any) -> None:
        hits = self.check_candidate(**kwargs)
        if hits:
            detail = "; ".join(f"{h.reason}({h.origin}:{h.matched_value[:16]})" for h in hits)
            raise ValueError(f"DECONTAMINATION VIOLATION: {detail}")

    def filter_rows(self, rows: Iterable[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        kept: list[dict[str, Any]] = []
        dropped: list[dict[str, Any]] = []
        for row in rows:
            hits = self.check_candidate(
                file_sha256=str(row.get("file_sha256") or ""),
                item_id=str(row.get("id") or row.get("task_id") or ""),
                source_repo=str(row.get("source_repo") or ""),
                source_id=str(row.get("source_id") or row.get("id") or ""),
                text=str(row.get("prompt_text") or row.get("text") or ""),
                image_sha256=str(row.get("image_sha256") or ""),
            )
            if hits:
                rec = dict(row)
                rec["decontam_hits"] = [h.__dict__ for h in hits]
                dropped.append(rec)
            else:
                kept.append(dict(row))
        return kept, dropped

    def stats(self) -> dict[str, int]:
        cur = self.conn.cursor()
        return {
            tbl: int(cur.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            for tbl in ("file_hashes", "image_hashes", "sealed_ids", "denied_tasks", "text_hashes", "shingles")
        }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified SQLite decontamination index for NOCA Game.")
    parser.add_argument("--db", required=True, type=Path, help="Path to decontam_index.sqlite")
    parser.add_argument("--add-denylist", type=Path, default=None)
    parser.add_argument("--check-jsonl", type=Path, default=None)
    parser.add_argument("--stats", action="store_true")
    args = parser.parse_args(argv)

    with DecontamIndex(args.db) as idx:
        if args.add_denylist:
            n = idx.add_denylist_json(args.add_denylist, origin=args.add_denylist.name)
            print(f"added_denylist_entries={n}")
        if args.check_jsonl:
            rows = [json.loads(line) for line in args.check_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            kept, dropped = idx.filter_rows(rows)
            print(json.dumps({"kept": len(kept), "dropped": len(dropped)}, indent=2))
            if dropped:
                return 2
        if args.stats or (not args.add_denylist and not args.check_jsonl):
            print(json.dumps(idx.stats(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
