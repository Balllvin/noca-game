#!/usr/bin/env python3
"""Shared invariants, physics-only guards, BS-D-1.2-Flash helpers, and token supervision for NOCA Game."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import difflib
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

BASE_MODEL_ID = "google/gemma-4-E2B-it"
DEFAULT_BSD12_DIR = Path("/Users/alvin/models/BS-D-1.2-Flash")
BSD_METAL_PY = Path("/Users/alvin/src/bs-decider-metal/python")
CALIBRATION_PATH = DEFAULT_BSD12_DIR / "calibration.json"

# OOD per-type calibrated temperatures from BS-D-1.2-Flash/calibration.json (v2).
BSD12_PER_TYPE_TEMP: dict[str, float] = {
    "noul": 1.771855,
    "score": 1.35415,
    "choice": 1.75,
}

# Exact 4 high-FP probes proven unsuitable as hard vetoes in NOCA 1.2 audit (n=704).
#   overthinking_or_bloat: P=0.021 (142 FP)
#   empty_or_blind_action: P=0.000 (91 FP)
#   schema_or_arg_defect:  P=0.188 (52 FP)
#   is_looping_or_stuck:   P=0.263 (14 FP)
DISABLED_HARD_VETO_PROBES: frozenset[str] = frozenset({
    "overthinking_or_bloat",
    "empty_or_blind_action",
    "schema_or_arg_defect",
    "is_looping_or_stuck",
})

# Physics-only / Natural Thinking training contract (mirrors Dory 2.0 + user rules).
GAME_TRAINING_CONTRACT: dict[str, Any] = {
    "base_model": BASE_MODEL_ID,
    "max_seq_len": 0,
    "max_new_tokens": None,
    "enable_thinking": True,
    "think_budget": None,
    "trunc_penalty": 0.0,
    "loop_penalty": 1.0,
    "refusal_gate_max": 0.05,
    "bsd_quant": "INT8",
    "bsd_mode": "isolated",
    "bsd_prefix_cache_mb": 0,
    "bsd_num_workers": 1,
    "bsd_payload_key": "state",
    "allow_post_rl_sft_polish": False,
}

# Exact tool-response tokens that MUST stay supervised (never masked to -100).
SUPERVISED_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|tool_response>",
    "<tool_response|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|channel>thought",
    "<channel|>",
)

THOUGHT_DILUTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bdo\s+not\s+think\b", re.I),
    re.compile(r"\bdon'?t\s+think\b", re.I),
    re.compile(r"\bno\s+thinking\b", re.I),
    re.compile(r"\bskip\s+thinking\b", re.I),
    re.compile(r"\bwithout\s+thinking\b", re.I),
    re.compile(r"\bthink\s+briefly\s+or\s+not\s+at\s+all\b", re.I),
    re.compile(r"\bconfirmed\s+from\s+the\s+verified\s+inputs\s+above\.?", re.I),
    re.compile(r"\binstant\s+action\s+no\s+reasoning\b", re.I),
)

# Catches unobservable HUD prompts like cs2_tiny's fatal "no HUD rendered" bug.
UNOBSERVABLE_HUD_DISCLAIMER_RE = re.compile(
    r"(no\s+hud\s+rendered|hud\s+not\s+rendered|without\s+hud|no\s+hud\s+visible|"
    r"hud\s+hidden|off[- ]?screen\s+state|unrendered\s+hud|no\s+minimap\s+rendered)",
    re.I,
)
UNOBSERVABLE_HUD_ASK_RE = re.compile(
    r"\b(hp|health|armor|armour|ammo|magazine|clip|money|cash|pos\s*\(\s*x\s*,?\s*y\s*,?\s*z\s*\)|"
    r"xyz|coordinates\s*\(x,\s*y,\s*z\)|world\s+pos|player\s+position|velocity\s*\(vx)\b",
    re.I,
)

TERMINATE_CALL_RE = re.compile(
    r"<\|tool_call>call:(?:terminate|finish|done|end_game)\b",
    re.I,
)
TOOL_CALL_OPEN_RE = re.compile(r"<\|tool_call>")
TOOL_CALL_CLOSE_RE = re.compile(r"<tool_call\|>")
TOOL_RESP_OPEN_RE = re.compile(r"<\|tool_response>")
TOOL_RESP_CLOSE_RE = re.compile(r"<tool_response\|>")
_DIVIDER_RE = re.compile(r"^[\s\-_=*~`|+#.]{8,}$")
_NUMERIC_CSV_RE = re.compile(r"^[\d\s,.;:+\-/%]+$")
_STRUCTURED_PREFIXES = ("| ", "assert ", "{name:", "def ", "class ", "import ", "from ")

MAX_STATE_CHARS = 12000


def assert_no_artificial_caps(
    *,
    max_seq_len: int = 0,
    max_new_tokens: int | None = None,
    think_budget: int | None = None,
    enable_thinking: bool = True,
    trunc_penalty: float = 0.0,
    loop_penalty: float = 1.0,
) -> None:
    """Enforce physics-only limits and Natural Thinking across every stage."""
    if int(max_seq_len) != 0:
        raise ValueError(f"Artificial max_seq_len={max_seq_len} forbidden; pass 0 for auto-physics.")
    if max_new_tokens is not None:
        raise ValueError(f"Artificial max_new_tokens={max_new_tokens} forbidden; use physics headroom only.")
    if think_budget is not None:
        raise ValueError(f"Artificial think_budget={think_budget} forbidden; Natural Thinking only.")
    if not enable_thinking:
        raise ValueError("enable_thinking must stay True (Natural Thinking only).")
    if float(trunc_penalty) != 0.0:
        raise ValueError(f"trunc_penalty must be 0.0, got {trunc_penalty}.")
    if float(loop_penalty) != 1.0:
        raise ValueError(f"loop_penalty must be 1.0, got {loop_penalty}.")


def assert_no_local_metal_policy_run(device_or_backend: str) -> None:
    """Guard policy training/RL/eval scripts against accidental local Mac Metal execution."""
    val = str(device_or_backend or "").strip().lower()
    if val in ("mps", "metal", "mlx", "apple_metal") and os.environ.get("NOCA_GAME_ALLOW_LOCAL_DEBUG_TORCH") != "1":
        raise RuntimeError(
            f"Policy compute on local Mac Metal ({device_or_backend!r}) is forbidden. "
            "Run policy training/RL/evals on Colab GPUs via training/colab_runner.sh."
        )


def load_bsd_per_type_temp(calibration_path: Path = CALIBRATION_PATH) -> dict[str, float]:
    """Load calibrated OOD per_type_temperature dict from BS-D-1.2-Flash calibration.json."""
    if calibration_path.is_file():
        data = json.loads(calibration_path.read_text(encoding="utf-8"))
        pt = data.get("ood_per_type_temperature") or data.get("per_type_temperature")
        if isinstance(pt, dict) and {"noul", "score", "choice"} <= set(pt.keys()):
            return {k: float(pt[k]) for k in ("noul", "score", "choice")}
    return dict(BSD12_PER_TYPE_TEMP)


def open_bsd12_decider(
    model_dir: Path = DEFAULT_BSD12_DIR,
    *,
    quant: str = "INT8",
    mode: str = "isolated",
    prefix_cache_mb: int = 0,
    num_workers: int = 1,
) -> Any:
    """Open local BS-D-1.2-Flash strictly with isolated INT8, prefix_cache_mb=0, num_workers=1."""
    if int(prefix_cache_mb) != 0:
        raise ValueError(f"BS-D-1.2-Flash requires prefix_cache_mb=0, got {prefix_cache_mb}.")
    if int(num_workers) != 1:
        raise ValueError(f"BS-D-1.2-Flash requires num_workers=1, got {num_workers}.")
    if mode != "isolated":
        raise ValueError(f"BS-D-1.2-Flash requires mode='isolated', got {mode!r}.")
    if str(quant).upper() != "INT8":
        raise ValueError(f"BS-D-1.2-Flash requires quant='INT8', got {quant!r}.")
    if BSD_METAL_PY.exists() and str(BSD_METAL_PY) not in sys.path:
        sys.path.insert(0, str(BSD_METAL_PY))
    from bs_decider_metal import Decider  # type: ignore

    return Decider(
        str(model_dir),
        mode="isolated",
        quant="INT8",
        prefix_cache_mb=0,
        num_workers=1,
    )


def head_tail_window(text: str, max_chars: int = MAX_STATE_CHARS) -> str:
    """Preserve BOTH head (task/verifier header) and tail (final tool call/outcome)."""
    s = str(text or "")
    if len(s) <= max_chars:
        return s
    marker = "\n...[MIDDLE_OMITTED]...\n"
    avail = max(64, max_chars - len(marker))
    head = avail // 2
    tail = avail - head
    return s[:head] + marker + s[-tail:]


def kv_cache_bytes_for_seq_len(
    config: Mapping[str, Any],
    seq_len: int,
    *,
    kv_quant: str = "bf16",
) -> int:
    tc = config.get("text_config") if isinstance(config.get("text_config"), Mapping) else config
    num_layers = int(tc.get("num_hidden_layers") or 35)
    num_kv_shared = int(tc.get("num_kv_shared_layers") or 0)
    non_shared = max(1, num_layers - num_kv_shared)
    layer_types = list(tc.get("layer_types") or ["full_attention"] * num_layers)[:non_shared]
    n_kv_heads = int(tc.get("num_key_value_heads") or 1)
    head_dim_swa = int(tc.get("head_dim") or 256)
    head_dim_full = int(tc.get("global_head_dim") or head_dim_swa)
    sliding_window = int(tc.get("sliding_window") or seq_len)

    if kv_quant == "int8_row":
        elem_bytes, scale_bytes_per_row = 1, 4
    elif kv_quant in ("bf16", "fp16"):
        elem_bytes, scale_bytes_per_row = 2, 0
    elif kv_quant == "fp32":
        elem_bytes, scale_bytes_per_row = 4, 0
    else:
        raise ValueError(f"Unsupported kv_quant={kv_quant!r}")

    n_full = sum(1 for lt in layer_types if lt == "full_attention")
    n_swa = len(layer_types) - n_full
    eff_swa_len = min(int(seq_len), sliding_window)
    full_per_tok = n_full * 2 * n_kv_heads * (head_dim_full * elem_bytes + scale_bytes_per_row)
    swa_per_tok = n_swa * 2 * n_kv_heads * (head_dim_swa * elem_bytes + scale_bytes_per_row)
    return int(seq_len) * full_per_tok + eff_swa_len * swa_per_tok


def compute_physical_context_limit(
    config_or_dir: Path | str | Mapping[str, Any],
    free_vram_bytes: int,
    *,
    batch_size: int = 1,
    kv_quant: str = "bf16",
    activation_bytes_per_tok: int = 0,
    reserve_frac: float = 0.80,
    min_ctx: int = 1024,
) -> int:
    """Compute max context dynamically from model config.json and free GPU VRAM."""
    if isinstance(config_or_dir, Mapping):
        cfg: Mapping[str, Any] = config_or_dir
    else:
        p = Path(config_or_dir)
        cfg_path = p if p.is_file() else p / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), Mapping) else cfg
    max_pos = int(tc.get("max_position_embeddings") or 131072)
    usable = max(0, int(free_vram_bytes * reserve_frac))
    per_seq_budget = usable // max(1, int(batch_size))

    def _fits(seq_len: int) -> bool:
        need = kv_cache_bytes_for_seq_len(cfg, seq_len, kv_quant=kv_quant)
        need += int(seq_len) * max(0, int(activation_bytes_per_tok))
        return need <= per_seq_budget

    if not _fits(min_ctx):
        return max(256, (min_ctx // 256) * 256)
    if _fits(max_pos):
        return max_pos
    lo, hi = min_ctx, max_pos
    while hi - lo > 1024:
        mid = ((lo + hi) // 2) // 1024 * 1024
        if mid <= lo:
            break
        if _fits(mid):
            lo = mid
        else:
            hi = mid
    return min(max_pos, max(min_ctx, (lo // 1024) * 1024))


def _detect_token_loop(token_ids: Sequence[int]) -> tuple[bool, str]:
    n = len(token_ids)
    if n < 32:
        return False, ""
    tail = token_ids[-512:]
    m = len(tail)
    last = tail[-1]
    run = 0
    for t in reversed(tail):
        if t == last:
            run += 1
        else:
            break
    if run >= 32:
        return True, f"tok_repeat:1x{run}"
    for p in range(2, min(65, m // 4 + 1)):
        need = 4 if p >= 16 else 6
        if m < p * need:
            continue
        unit = tail[m - p :]
        if len(set(unit)) < 2:
            continue
        reps = 1
        pos = m - 2 * p
        while pos >= 0 and tail[pos : pos + p] == unit:
            reps += 1
            pos -= p
        if reps >= need:
            return True, f"tok_cycle:{p}x{reps}"
    return False, ""


def _scan_text_window(seg: str) -> tuple[bool, str]:
    n = len(seg)
    if n < 128:
        return False, ""
    for p in range(32, min(800, n // 4) + 1):
        need = 4 if p >= 120 else 5
        if n < p * need:
            break
        unit = seg[n - p :]
        compact = re.sub(r"\s+", "", unit)
        if len(compact) < 16 or len(set(compact)) < 6:
            continue
        if _DIVIDER_RE.match(unit) or _NUMERIC_CSV_RE.match(unit):
            continue
        reps = 1
        pos = n - 2 * p
        while pos >= 0 and seg[pos : pos + p] == unit:
            reps += 1
            pos -= p
        if reps >= need:
            return True, f"exact_cycle:{p}x{reps}"
    for p in range(80, min(500, n // 3) + 1, 16):
        b0 = seg[n - 3 * p : n - 2 * p]
        b1 = seg[n - 2 * p : n - p]
        b2 = seg[n - p :]
        if _DIVIDER_RE.match(b0) or _NUMERIC_CSV_RE.match(b0):
            continue
        if len(set(re.sub(r"\s+", "", b0))) < 6:
            continue
        if difflib.SequenceMatcher(None, b0, b1).ratio() > 0.92 and difflib.SequenceMatcher(None, b1, b2).ratio() > 0.92:
            if not (
                any(ln.lstrip().startswith(_STRUCTURED_PREFIXES) for ln in b0.splitlines())
                and b0 != b1
                and b1 != b2
            ):
                return True, f"near_cycle:{p}x3"
    norm = re.sub(r"\d+", "#", seg[-1200:])
    for p in range(4, min(64, len(norm) // 16) + 1):
        unit = norm[len(norm) - p :]
        if "#" not in unit or len(re.sub(r"\s+", "", unit)) < 3:
            continue
        reps = 1
        pos = len(norm) - 2 * p
        while pos >= 0 and norm[pos : pos + p] == unit:
            reps += 1
            pos -= p
        if reps >= 16:
            return True, f"counting_cycle:{p}x{reps}"
    return False, ""


def detect_repetition_loop(text: str, token_ids: Sequence[int] | None = None) -> tuple[bool, str]:
    """Detect genuine repetition loops (sole permitted runaway stop rule)."""
    if token_ids is not None and len(token_ids) >= 32:
        hit, why = _detect_token_loop(token_ids)
        if hit:
            return True, why
    raw = text or ""
    if len(raw) < 128:
        return False, ""
    regions: list[tuple[str, str]] = []
    for sep in ("<channel|>", "</think>"):
        if sep in raw:
            t_part, a_part = raw.split(sep, 1)
            if t_part:
                regions.append(("think", t_part[-4000:]))
            if a_part:
                regions.append(("post_think", a_part[-4000:]))
            break
    regions.append(("tail", raw[-4000:]))
    for tag, seg in regions:
        hit, why = _scan_text_window(seg)
        if hit:
            return True, f"{tag}:{why}"
    return False, ""


def has_thought_dilution(text: str) -> str | None:
    """Return reason string if text contains 'do not think' or stub boilerplate."""
    for pat in THOUGHT_DILUTION_PATTERNS:
        m = pat.search(text or "")
        if m:
            return f"thought_dilution:{m.group(0).strip().lower()}"
    return None


def has_unobservable_hud_label(prompt_text: str, target_text: str = "", meta: Mapping[str, Any] | None = None) -> str | None:
    """Detect cs2_tiny-style unobservable HUD labels (asking HP/Armor/Ammo/xyz with no HUD rendered)."""
    m = meta or {}
    hud_rendered = m.get("hud_rendered")
    prompt = str(prompt_text or "")
    target = str(target_text or "")
    combined_ctx = prompt + "\n" + str(m.get("visible_hud_note") or "")
    disclaimer = UNOBSERVABLE_HUD_DISCLAIMER_RE.search(combined_ctx)
    if hud_rendered is False or disclaimer:
        ask = UNOBSERVABLE_HUD_ASK_RE.search(prompt) or UNOBSERVABLE_HUD_ASK_RE.search(target)
        if ask:
            why = "meta.hud_rendered=False" if hud_rendered is False else f"disclaimer={disclaimer.group(0)!r}"
            return f"unobservable_hud_label:{why}:field={ask.group(0)!r}"
    return None


def check_tool_tag_balance(text: str, *, require_tool_response_when_called: bool = False) -> list[str]:
    """Verify <|tool_call>...<tool_call|> and <|tool_response>...<tool_response|> tags are balanced."""
    errors: list[str] = []
    tc_open = len(TOOL_CALL_OPEN_RE.findall(text))
    tc_close = len(TOOL_CALL_CLOSE_RE.findall(text))
    tr_open = len(TOOL_RESP_OPEN_RE.findall(text))
    tr_close = len(TOOL_RESP_CLOSE_RE.findall(text))
    if tc_open != tc_close:
        errors.append(f"unbalanced_tool_call:{tc_open}!={tc_close}")
    if tr_open != tr_close:
        errors.append(f"unbalanced_tool_response:{tr_open}!={tr_close}")
    if require_tool_response_when_called and tc_open > 0 and tr_open == 0:
        errors.append("missing_tool_response")
    if tr_open > tc_open and require_tool_response_when_called:
        errors.append(f"orphan_tool_response:{tr_open}>{tc_open}")
    term_calls = len(TERMINATE_CALL_RE.findall(text))
    if term_calls > 1:
        errors.append(f"chained_terminate:{term_calls}")
    if tc_open > 0 and term_calls > 0 and tc_open > term_calls:
        errors.append("terminate_chained_with_action")
    return errors


def build_supervised_labels(
    token_ids: Sequence[int],
    assistant_spans: Sequence[tuple[int, int]],
    *,
    tool_response_token_ids: Sequence[int] | None = None,
) -> list[int]:
    """Build SFT loss labels with ZERO -100 masking on <|tool_response> tokens.

    Unlike NOCA 1.2's buggy gemma4_compat.py:948-949, every assistant turn and
    every explicit tool-response span/token inside supervised spans keeps its token
    ID label (not -100). If tool_response_token_ids are passed, verify none of
    their occurrences inside assistant_spans are masked.
    """
    n = len(token_ids)
    labels = [-100] * n
    for start, end in assistant_spans:
        s = max(0, min(n, int(start)))
        e = max(s, min(n, int(end)))
        for i in range(s, e):
            labels[i] = int(token_ids[i])
    if tool_response_token_ids:
        tr_set = {int(t) for t in tool_response_token_ids}
        for i, tok in enumerate(token_ids):
            if int(tok) in tr_set and labels[i] == -100:
                # Explicitly keep tool_response boundary tokens supervised when present in trace.
                labels[i] = int(tok)
    return labels


def assert_tool_response_not_masked(
    token_ids: Sequence[int],
    labels: Sequence[int],
    tool_response_token_ids: Sequence[int],
) -> None:
    """Fail immediately if any <|tool_response> token is masked to -100."""
    if len(token_ids) != len(labels):
        raise ValueError(f"token_ids len {len(token_ids)} != labels len {len(labels)}")
    tr_set = {int(t) for t in tool_response_token_ids}
    masked_positions = [i for i, (t, lbl) in enumerate(zip(token_ids, labels)) if int(t) in tr_set and int(lbl) == -100]
    if masked_positions:
        raise ValueError(f"<|tool_response> token(s) illegally masked to -100 at positions {masked_positions[:10]}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_write_json(path: Path | str, payload: Any) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True, ensure_ascii=True)
            fh.write("\n")
        os.replace(tmp_name, dst)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return dst


def write_sha256sums(directory: Path | str, files: Sequence[Path] | None = None) -> Path:
    d = Path(directory)
    targets = sorted(files) if files is not None else sorted(p for p in d.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
    lines = [f"{sha256_file(p)}  {p.name}" for p in targets]
    out = d / "SHA256SUMS.txt"
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out


def read_jsonl_any(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    rows: list[dict[str, Any]] = []
    with opener(p, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl_any(path: Path | str, rows: Sequence[Mapping[str, Any]]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    os.close(fd)
    try:
        if p.suffix == ".gz":
            with gzip.open(tmp_name, "wt", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(dict(row), ensure_ascii=True) + "\n")
        else:
            with open(tmp_name, "w", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(dict(row), ensure_ascii=True) + "\n")
        os.replace(tmp_name, p)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return p


def load_yaml_subset(path: Path | str) -> dict[str, Any]:
    """Load YAML via PyYAML when installed, or strict zero-dep subset parser for adapter configs."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        parsed = yaml.safe_load(text)
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    except ImportError:
        return _parse_simple_yaml(text)


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if val in ("true", "True"):
        return True
    if val in ("false", "False"):
        return False
    if val in ("null", "None", "~", ""):
        return None
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    try:
        if "." not in val and "e" not in val.lower():
            return int(val)
        return float(val)
    except ValueError:
        return val


def _strip_yaml_comment(line: str) -> str:
    in_quote: str | None = None
    for i, ch in enumerate(line):
        if ch in ("'", '"') and (i == 0 or line[i - 1] != "\\"):
            if in_quote == ch:
                in_quote = None
            elif in_quote is None:
                in_quote = ch
        elif ch == "#" and in_quote is None:
            return line[:i]
    return line


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any] | list[Any]]] = [(-1, root)]
    lines = text.splitlines()
    for idx, raw_line in enumerate(lines):
        clean = _strip_yaml_comment(raw_line).rstrip()
        if not clean.strip():
            continue
        indent = len(clean) - len(clean.lstrip(" "))
        content = clean.lstrip(" ")
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if content.startswith("- "):
            item_raw = content[2:].strip()
            if not isinstance(parent, list):
                raise ValueError(f"YAML list item without list parent at line {idx + 1}: {raw_line}")
            parent.append(_parse_scalar(item_raw))
            continue
        if ":" not in content:
            raise ValueError(f"Invalid YAML line {idx + 1}: {raw_line}")
        key, rest = content.split(":", 1)
        key = key.strip()
        rest = rest.strip()
        if not isinstance(parent, dict):
            raise ValueError(f"YAML mapping entry inside list at line {idx + 1}: {raw_line}")
        if rest == "":
            # Peek next non-empty line to choose list vs dict
            child: dict[str, Any] | list[Any] = {}
            for nxt in lines[idx + 1 :]:
                nc = _strip_yaml_comment(nxt).strip()
                if not nc:
                    continue
                if nc.startswith("- "):
                    child = []
                break
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(rest)
    return root
