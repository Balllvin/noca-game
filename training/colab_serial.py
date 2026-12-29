#!/usr/bin/env python3
"""Strictly sequential Colab CLI guard for NOCA Game.

Hard rules enforced in code:
  - Strictly one `colab` CLI call at a time (`fcntl.flock`).
  - Uploads strictly <= 28 MB per call.
  - Downloads strictly <= 100 MB per call.
  - NEVER runs `colab usage` or `colab sessions`.
  - NEVER passes tokens/secrets on argv.
  - Requires durable HF rollout-shard `.jsonl.gz` + SHA-256 archival receipt BEFORE
    deleting any local staging shard (fixes NOCA 1.2's 47 vanished RL shards!).
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Any

MAX_UPLOAD_BYTES = 28 * 1024 * 1024
MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024
FORBIDDEN_SUBCOMMANDS = frozenset({"usage", "sessions"})
DEFAULT_LOCK_PATH = Path.home() / ".config" / "colab-cli" / "noca_game_serial.lock"

_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")
_SECRET_KEY_RE = re.compile(r"(token|secret|password|api[_-]?key|auth|bearer|credential)", re.IGNORECASE)


def redact_secrets(text: str) -> str:
    out = _HF_TOKEN_RE.sub("hf_[REDACTED]", text or "")
    out = re.sub(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{8,}", r"\1[REDACTED]", out, flags=re.IGNORECASE)
    return out


def validate_colab_argv(argv: Sequence[str], *, local_size_bytes: int | None = None) -> None:
    if not argv:
        raise ValueError("Empty colab command.")
    sub = argv[0].strip().lower()
    if sub in FORBIDDEN_SUBCOMMANDS:
        raise ValueError(f"colab subcommand {sub!r} is strictly forbidden.")

    for i, tok in enumerate(argv):
        if _HF_TOKEN_RE.search(tok):
            raise ValueError("Refusing HF token literal on colab CLI argv; pass via stdin.")
        if tok == "--env" and i + 1 < len(argv):
            key = argv[i + 1].split("=", 1)[0]
            if _SECRET_KEY_RE.search(key):
                raise ValueError(f"Refusing secret env var {key!r} on colab argv.")
        elif tok.startswith("--env="):
            key = tok[len("--env=") :].split("=", 1)[0]
            if _SECRET_KEY_RE.search(key):
                raise ValueError(f"Refusing secret env var {key!r} on colab argv.")

    if sub == "upload":
        pos: list[str] = []
        skip_next = False
        for tok in argv[1:]:
            if skip_next:
                skip_next = False
                continue
            if tok in ("-s", "--session", "-c", "--client-oauth-config", "--config", "--auth"):
                skip_next = True
                continue
            if tok.startswith("-"):
                continue
            pos.append(tok)
        if len(pos) < 2:
            raise ValueError("colab upload requires local_path and remote_path.")
        size = local_size_bytes if local_size_bytes is not None else Path(pos[0]).stat().st_size
        if size > MAX_UPLOAD_BYTES:
            raise ValueError(f"Upload size {size} exceeds hard 28 MB limit ({MAX_UPLOAD_BYTES} bytes).")
    if sub == "download" and local_size_bytes is not None and local_size_bytes > MAX_DOWNLOAD_BYTES:
        raise ValueError(f"Download size {local_size_bytes} exceeds hard 100 MB limit ({MAX_DOWNLOAD_BYTES} bytes).")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_durable_shard_receipt(local_shard: Path, receipt_path: Path) -> Mapping[str, Any]:
    """Verify durable HF `.jsonl.gz` archival receipt + SHA-256 BEFORE deleting staging."""
    if not local_shard.is_file():
        raise FileNotFoundError(f"Local shard not found: {local_shard}")
    if local_shard.suffix != ".gz" or not local_shard.name.endswith(".jsonl.gz"):
        raise ValueError(f"Rollout shard must be compressed .jsonl.gz, got {local_shard.name}")
    if not receipt_path.is_file():
        raise FileNotFoundError(f"Durable archival receipt missing: {receipt_path} — REFUSING to delete staging!")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    uri = str(receipt.get("durable_uri") or "")
    if not (uri.startswith("hf://") or uri.startswith("https://huggingface.co/")):
        raise ValueError(f"Invalid durable_uri in receipt: {uri!r} (must point to HF dataset archive).")
    expected_sha = str(receipt.get("sha256") or "").strip().lower()
    if len(expected_sha) != 64:
        raise ValueError("Archival receipt missing valid 64-hex SHA-256.")
    actual_sha = sha256_file(local_shard)
    if actual_sha != expected_sha:
        raise ValueError(f"SHA-256 mismatch for {local_shard.name}: local={actual_sha} receipt={expected_sha}")
    if not receipt.get("upload_verified"):
        raise ValueError("Archival receipt upload_verified is not True.")
    return receipt


def safe_delete_staged_shard(local_shard: Path, receipt_path: Path) -> None:
    """Delete staged shard ONLY after verifying durable HF archival receipt + SHA-256."""
    verify_durable_shard_receipt(local_shard, receipt_path)
    local_shard.unlink()


@contextmanager
def serial_lock(lock_path: Path = DEFAULT_LOCK_PATH) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def run_colab(
    argv: Sequence[str],
    *,
    stdin_text: str | None = None,
    timeout_s: float = 240.0,
    receipt_path: Path | None = None,
    lock_path: Path = DEFAULT_LOCK_PATH,
    expected_download_bytes: int | None = None,
    dry_run: bool = False,
) -> subprocess.CompletedProcess[str]:
    validate_colab_argv(argv, local_size_bytes=expected_download_bytes if argv and argv[0] == "download" else None)
    if dry_run:
        return subprocess.CompletedProcess(["colab", *argv], 0, stdout="DRY_RUN\n", stderr="")
    t0 = time.time()
    with serial_lock(lock_path):
        proc = subprocess.run(
            ["colab", *argv],
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    if argv[0] == "download" and proc.returncode == 0 and len(argv) >= 3:
        dst = Path(argv[2])
        if dst.is_file() and dst.stat().st_size > MAX_DOWNLOAD_BYTES:
            dst.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded file exceeded 100 MB cap and was removed: {dst}")
    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": round(time.time(), 3),
            "cmd": ["colab", *(redact_secrets(t) for t in argv)],
            "returncode": proc.returncode,
            "elapsed_s": round(time.time() - t0, 3),
            "stdout_tail": redact_secrets(proc.stdout[-500:]),
            "stderr_tail": redact_secrets(proc.stderr[-500:]),
        }
        with open(receipt_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    return proc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sequential Colab CLI guard for NOCA Game.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate")
    p_val.add_argument("--size-bytes", type=int, default=None)
    p_val.add_argument("colab_argv", nargs=argparse.REMAINDER)

    p_run = sub.add_parser("run")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--receipt", type=Path, default=None)
    p_run.add_argument("--expected-download-bytes", type=int, default=None)
    p_run.add_argument("colab_argv", nargs=argparse.REMAINDER)

    p_del = sub.add_parser("delete-staged")
    p_del.add_argument("--shard", required=True, type=Path)
    p_del.add_argument("--receipt", required=True, type=Path)

    args = parser.parse_args(argv)
    if args.cmd == "validate":
        ca = [a for a in args.colab_argv if a != "--"] if args.colab_argv[:1] == ["--"] else args.colab_argv
        validate_colab_argv(ca, local_size_bytes=args.size_bytes)
        print("OK")
        return 0
    if args.cmd == "run":
        ca = [a for a in args.colab_argv if a != "--"] if args.colab_argv[:1] == ["--"] else args.colab_argv
        proc = run_colab(ca, receipt_path=args.receipt, expected_download_bytes=args.expected_download_bytes, dry_run=args.dry_run)
        if proc.stdout:
            print(proc.stdout, end="")
        if proc.stderr:
            print(proc.stderr, end="")
        return proc.returncode
    if args.cmd == "delete-staged":
        safe_delete_staged_shard(args.shard, args.receipt)
        print(f"DELETED_VERIFIED {args.shard}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
