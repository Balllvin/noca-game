"""Stockfish 18 UCI subprocess wrapper (GPL-3.0 isolated subprocess boundary).

Auto-detects STOCKFISH_PATH, /opt/homebrew/bin/stockfish, or PATH (`stockfish`).
Guarantees clean shutdown via close(), context manager, and atexit cleanup.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import math
import os
import re
import shutil
import subprocess
import threading
import weakref

_LIVE_ENGINES: set[weakref.ref[StockfishEngine]] = set()
_LIVE_LOCK = threading.Lock()

_SCORE_CP_RE = re.compile(r"\bscore cp (-?\d+)\b")
_SCORE_MATE_RE = re.compile(r"\bscore mate (-?\d+)\b")
_WDL_RE = re.compile(r"\bwdl (\d+) (\d+) (\d+)\b")
_MULTIPV_RE = re.compile(r"\bmultipv (\d+)\b")
_PV_RE = re.compile(r"\bpv (.+)$")
_BESTMOVE_RE = re.compile(r"^bestmove (\S+)")


def find_stockfish_binary(explicit_path: str | None = None) -> str:
    candidates = [
        explicit_path,
        os.environ.get("STOCKFISH_PATH"),
        "/opt/homebrew/bin/stockfish",
        shutil.which("stockfish"),
    ]
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    raise FileNotFoundError(
        "Stockfish binary not found. Set STOCKFISH_PATH or install stockfish (brew install stockfish / apt install stockfish)."
    )


def cp_to_win_prob(cp: int | None, mate: int | None = None) -> float:
    """Convert centipawn/mate evaluation from side-to-move perspective to [0, 1]."""
    if mate is not None:
        if mate > 0:
            return 1.0
        if mate < 0:
            return 0.0
        return 0.0
    if cp is None:
        return 0.5
    # Standard logistic curve anchored near Stockfish's historical 400cp scaling.
    return 1.0 / (1.0 + math.pow(10.0, -max(-2000, min(2000, cp)) / 400.0))


@dataclass(frozen=True)
class EngineLine:
    multipv: int
    move_uci: str
    cp: int | None
    mate: int | None
    wdl: tuple[int, int, int] | None
    win_prob: float
    pv: tuple[str, ...]


@dataclass(frozen=True)
class EngineAnalysis:
    best_move: str | None
    cp: int | None
    mate: int | None
    wdl: tuple[int, int, int] | None
    win_prob: float
    depth: int
    lines: tuple[EngineLine, ...]


def _cleanup_all_engines() -> None:
    with _LIVE_LOCK:
        refs = list(_LIVE_ENGINES)
    for ref in refs:
        eng = ref()
        if eng is not None:
            eng.close()


atexit.register(_cleanup_all_engines)


class StockfishEngine:
    """Managed single-process Stockfish UCI client with (fen, depth, multipv) cache."""

    def __init__(
        self,
        binary_path: str | None = None,
        *,
        threads: int = 1,
        hash_mb: int = 16,
        cache_size: int = 4096,
    ) -> None:
        self.binary_path = find_stockfish_binary(binary_path)
        self.threads = max(1, int(threads))
        self.hash_mb = max(1, int(hash_mb))
        self._cache_size = cache_size
        self._cache: dict[tuple[str, int, int], EngineAnalysis] = {}
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._closed = False
        self._self_ref = weakref.ref(self)
        with _LIVE_LOCK:
            _LIVE_ENGINES.add(self._self_ref)
        self._start()

    def _send(self, cmd: str) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(cmd + "\n")
        self._proc.stdin.flush()

    def _readline(self) -> str:
        assert self._proc is not None and self._proc.stdout is not None
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Stockfish process terminated unexpectedly (exit={self._proc.poll()}).")
        return line.strip()

    def _start(self) -> None:
        self._proc = subprocess.Popen(
            [self.binary_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        try:
            self._send("uci")
            while True:
                if self._readline() == "uciok":
                    break
            self._send(f"setoption name Threads value {self.threads}")
            self._send(f"setoption name Hash value {self.hash_mb}")
            self._send("setoption name UCI_ShowWDL value true")
            self._send("isready")
            while True:
                if self._readline() == "readyok":
                    break
        except Exception:
            self._kill_proc()
            raise

    def _kill_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write("quit\n")
                    proc.stdin.flush()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=1.0)
        finally:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None and self._proc.poll() is None else None

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._kill_proc()
        with _LIVE_LOCK:
            _LIVE_ENGINES.discard(self._self_ref)

    def __enter__(self) -> StockfishEngine:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _ensure_alive(self) -> None:
        if self._closed:
            raise RuntimeError("StockfishEngine is closed.")
        if self._proc is None or self._proc.poll() is not None:
            self._kill_proc()
            self._start()

    def new_game(self) -> None:
        with self._lock:
            self._ensure_alive()
            self._send("ucinewgame")
            self._send("isready")
            while self._readline() != "readyok":
                pass

    def analyse(self, fen: str, *, depth: int = 8, multipv: int = 1) -> EngineAnalysis:
        depth = max(1, int(depth))
        multipv = max(1, int(multipv))
        cache_key = (fen, depth, multipv)
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached
            self._ensure_alive()
            self._send(f"setoption name MultiPV value {multipv}")
            self._send("isready")
            while self._readline() != "readyok":
                pass
            self._send(f"position fen {fen}")
            self._send(f"go depth {depth}")

            lines_by_idx: dict[int, EngineLine] = {}
            best_move: str | None = None
            while True:
                raw = self._readline()
                if raw.startswith("bestmove"):
                    m_bm = _BESTMOVE_RE.match(raw)
                    if m_bm and m_bm.group(1) != "(none)":
                        best_move = m_bm.group(1)
                    break
                if not raw.startswith("info ") or " score " not in raw:
                    continue
                if " upperbound " in raw or " lowerbound " in raw:
                    continue
                m_pv = _PV_RE.search(raw)
                pv_moves = tuple(m_pv.group(1).split()) if m_pv else ()
                if not pv_moves:
                    continue
                m_mpv = _MULTIPV_RE.search(raw)
                mpv_idx = int(m_mpv.group(1)) if m_mpv else 1
                m_mate = _SCORE_MATE_RE.search(raw)
                m_cp = _SCORE_CP_RE.search(raw)
                mate = int(m_mate.group(1)) if m_mate else None
                cp = int(m_cp.group(1)) if m_cp else None
                m_wdl = _WDL_RE.search(raw)
                wdl = (int(m_wdl.group(1)), int(m_wdl.group(2)), int(m_wdl.group(3))) if m_wdl else None
                if wdl is not None and sum(wdl) > 0:
                    wp = (wdl[0] + 0.5 * wdl[1]) / float(sum(wdl))
                else:
                    wp = cp_to_win_prob(cp, mate)
                lines_by_idx[mpv_idx] = EngineLine(
                    multipv=mpv_idx,
                    move_uci=pv_moves[0],
                    cp=cp,
                    mate=mate,
                    wdl=wdl,
                    win_prob=wp,
                    pv=pv_moves,
                )

            ordered = tuple(lines_by_idx[k] for k in sorted(lines_by_idx))
            top = ordered[0] if ordered else None
            if best_move is None and top is not None:
                best_move = top.move_uci
            analysis = EngineAnalysis(
                best_move=best_move,
                cp=top.cp if top else None,
                mate=top.mate if top else None,
                wdl=top.wdl if top else None,
                win_prob=top.win_prob if top else 0.5,
                depth=depth,
                lines=ordered,
            )
            if len(self._cache) >= self._cache_size:
                self._cache.clear()
            self._cache[cache_key] = analysis
            return analysis

    def perft(self, fen: str, depth: int) -> int:
        """Query Stockfish's own `go perft <depth>` for ground-truth move-gen verification."""
        with self._lock:
            self._ensure_alive()
            self._send(f"position fen {fen}")
            self._send(f"go perft {int(depth)}")
            while True:
                raw = self._readline()
                if raw.startswith("Nodes searched:"):
                    return int(raw.split(":", 1)[1].strip())
