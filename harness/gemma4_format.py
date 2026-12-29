"""Bug-free Gemma-4 chat/tool formatter, strict parser, and supervision mask.

Fixes NOCA 1.0-1.2 regressions:
  - Image-before-text user turn ordering enforced.
  - Zero dangling unclosed <|tool_response> emitted after tool_calls.
  - <|tool_response> and <tool_response|> delimiter tokens explicitly supervised
    (never silently masked to -100).
  - Natural Thinking ON with physics-only limits (max_seq_len=0, no caps).
  - Duplicate-key rejection and control-char validation on parsed tool args.
  - Observable-only prompt linting (blocks cs2_tiny HUD-less hallucinations).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import difflib
import json
import re
from typing import Any

from harness.protocol import (
    FORBIDDEN_ACTION_NAMES,
    GAME_CONTROL_TOOL_NAME,
    GAME_CONTROL_TOOL_SCHEMA,
    ActionBatch,
    ProtocolValidationError,
    validate_game_control_args,
)

SUPPORTED_VISION_TIERS: tuple[int, ...] = (560, 1120)
GEMMA4_BOI_TOKEN_ID = 255999
GEMMA4_IMAGE_TOKEN_ID = 258880
GEMMA4_EOI_TOKEN_ID = 258882
GEMMA4_AUDIO_TOKEN_IDS: frozenset[int] = frozenset({256000, 258881, 258883})

_DIVIDER_RE = re.compile(r"^[\s\-_=*~`|+#.]{8,}$")
_NUMERIC_CSV_RE = re.compile(r"^[\d\s,.;:+\-/%]+$")
_STRUCTURED_PREFIXES = ("| ", "assert ", "{name:", "def ", "class ", "import ", "from ")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

_HUD_ABSENCE_RE = re.compile(
    r"\b(?:no\s+hud(?:\s+rendered)?|without\s+(?:a\s+)?hud|hud\s+(?:is\s+)?(?:not\s+rendered|absent|hidden|disabled|off)"
    r"|unrendered\s+(?:hud|hp|health|armor|ammo|stats|radar|position)"
    r"|not\s+(?:rendered|shown|visible)\s+(?:on\s+screen|in\s+(?:the\s+)?(?:image|frame|hud)))\b",
    re.IGNORECASE,
)

_HIDDEN_STAT_PATTERNS: dict[str, re.Pattern[str]] = {
    "hp": re.compile(r"\b(?:hp|health(?:\s+points?)?)\b", re.IGNORECASE),
    "armor": re.compile(r"\barmor\b", re.IGNORECASE),
    "ammo": re.compile(r"\b(?:ammo|ammunition|magazine|mag\s+count|bullets?)\b", re.IGNORECASE),
    "xyz": re.compile(r"\b(?:pos\s*\(\s*x\s*,\s*y\s*,\s*z\s*\)|xyz|world\s+coordinates?|3d\s+position|player\s+coordinates?)\b", re.IGNORECASE),
    "money": re.compile(r"\b(?:money|cash|economy|credits?)\b", re.IGNORECASE),
}

_FORBIDDEN_ORACLE_LEAK_RE = re.compile(
    r"\b(?:hidden\s+state|mine\s+locations?|unrevealed\s+mines?|opponent(?:'s)?\s+hand|rng\s+seed|ground[\s_-]?truth\s+label)\b",
    re.IGNORECASE,
)

_FORBIDDEN_NO_THINK_RE = re.compile(
    r"\b(?:do\s+not\s+think|no\s+thinking|skip\s+thinking|without\s+thinking|disable\s+thinking)\b",
    re.IGNORECASE,
)


class ObservableOnlyError(ValueError):
    """Raised when a prompt asks for unrendered HUD or hidden simulator state."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = list(violations)
        super().__init__("Observable-only prompt violation(s): " + "; ".join(self.violations))


def assert_natural_thinking_policy(
    *,
    max_seq_len: int = 0,
    max_new_tokens: int | None = None,
    enable_thinking: bool = True,
    think_budget: int | None = None,
    trunc_penalty: float = 0.0,
    loop_penalty: float = 1.0,
    repeat_penalty: float = 1.0,
) -> None:
    if int(max_seq_len) != 0:
        raise ValueError(f"Artificial max_seq_len={max_seq_len} forbidden; pass 0 for physics-only context.")
    if max_new_tokens is not None:
        raise ValueError(f"Artificial max_new_tokens={max_new_tokens} forbidden; stop only on EOS or loop.")
    if not enable_thinking:
        raise ValueError("enable_thinking must remain True (Natural Thinking only).")
    if think_budget is not None:
        raise ValueError(f"Artificial think_budget={think_budget} forbidden; Natural Thinking only.")
    if float(trunc_penalty) != 0.0:
        raise ValueError(f"trunc_penalty must be 0.0, got {trunc_penalty}.")
    if float(loop_penalty) != 1.0:
        raise ValueError(f"loop_penalty must be 1.0, got {loop_penalty}.")
    if float(repeat_penalty) != 1.0:
        raise ValueError(f"repeat_penalty must be 1.0, got {repeat_penalty}.")


def _detect_token_loop(token_ids: Sequence[int]) -> tuple[bool, str]:
    n = len(token_ids)
    if n < 32:
        return False, ""
    tail = token_ids[-512:]
    m = len(tail)
    last = tail[-1]
    run = 0
    for tok in reversed(tail):
        if tok == last:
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
        if (
            difflib.SequenceMatcher(None, b0, b1).ratio() > 0.92
            and difflib.SequenceMatcher(None, b1, b2).ratio() > 0.92
        ):
            if not (
                any(ln.lstrip().startswith(_STRUCTURED_PREFIXES) for ln in b0.splitlines())
                and b0 != b1
                and b1 != b2
            ):
                return True, f"near_cycle:{p}x3"
    norm = re.sub(r"\d+", "#", seg[-1200:])
    if _NUMERIC_CSV_RE.match(seg[-1200:].strip()) or _DIVIDER_RE.match(seg[-1200:].strip()):
        return False, ""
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
    """Detect runaway token or text repetition loops without arbitrary token caps."""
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


def lint_observable_only(
    prompt_text: str,
    visible_hud_note: str,
    *,
    required_hud_keys: Sequence[str] = (),
) -> list[str]:
    """Return violations if prompt demands unrendered HUD stats or hidden state."""
    violations: list[str] = []
    prompt = prompt_text or ""
    hud = visible_hud_note or ""

    if _FORBIDDEN_NO_THINK_RE.search(prompt):
        violations.append("prompt disables Natural Thinking")
    if _FORBIDDEN_ORACLE_LEAK_RE.search(prompt):
        violations.append("prompt asks for hidden simulator state or oracle leak")

    hud_absent = bool(_HUD_ABSENCE_RE.search(hud) or _HUD_ABSENCE_RE.search(prompt))
    hud_lower = hud.lower()
    for stat_name, pat in _HIDDEN_STAT_PATTERNS.items():
        if not pat.search(prompt):
            continue
        if hud_absent:
            violations.append(f"prompt references {stat_name!r} while HUD is declared absent/unrendered")
        elif stat_name not in hud_lower and not (stat_name == "hp" and "health" in hud_lower):
            if stat_name == "xyz" or stat_name in required_hud_keys:
                violations.append(f"prompt references {stat_name!r} absent from visible_hud_note")

    for key in required_hud_keys:
        if key.lower() not in hud_lower:
            violations.append(f"required HUD key {key!r} is not listed as rendered in visible_hud_note")

    return violations


def assert_observable_only(
    prompt_text: str,
    visible_hud_note: str,
    *,
    required_hud_keys: Sequence[str] = (),
) -> None:
    violations = lint_observable_only(
        prompt_text,
        visible_hud_note,
        required_hud_keys=required_hud_keys,
    )
    if violations:
        raise ObservableOnlyError(violations)


def _escape_dsl_string(s: str) -> str:
    if _CONTROL_CHAR_RE.search(s):
        out: list[str] = []
        for ch in s:
            code = ord(ch)
            if code < 0x20 and ch not in ("\n", "\r", "\t"):
                out.append(f"\\u{code:04x}")
            elif ch == "\\":
                out.append("\\\\")
            else:
                out.append(ch)
        return "".join(out)
    return s.replace("\\", "\\\\").replace('<|"|>', '\\<|"|\\>')


def _unescape_dsl_string(s: str) -> str:
    if _CONTROL_CHAR_RE.search(s):
        raise ValueError("Unescaped control character in Gemma-4 string literal.")
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "\\" and i + 1 < n:
            nxt = s[i + 1]
            if nxt == "n":
                out.append("\n")
                i += 2
            elif nxt == "r":
                out.append("\r")
                i += 2
            elif nxt == "t":
                out.append("\t")
                i += 2
            elif nxt in ("\\", '"'):
                out.append(nxt)
                i += 2
            elif nxt == "u" and i + 6 <= n:
                hex_part = s[i + 2 : i + 6]
                out.append(chr(int(hex_part, 16)))
                i += 6
            else:
                out.append(nxt)
                i += 2
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _gemma4_fmt_arg(arg: Any, *, escape_keys: bool = True) -> str:
    if arg is None:
        raise ValueError("null values are forbidden in game_control Gemma-4 formatting.")
    if isinstance(arg, str):
        return f'<|"|>{_escape_dsl_string(arg)}<|"|>'
    if isinstance(arg, bool):
        return "true" if arg else "false"
    if isinstance(arg, Mapping):
        items = []
        for k in sorted(arg.keys()):
            kk = f'<|"|>{_escape_dsl_string(str(k))}<|"|>' if escape_keys else str(k)
            items.append(f"{kk}:{_gemma4_fmt_arg(arg[k], escape_keys=escape_keys)}")
        return "{" + ",".join(items) + "}"
    if isinstance(arg, (list, tuple)):
        return "[" + ",".join(_gemma4_fmt_arg(x, escape_keys=escape_keys) for x in arg) + "]"
    return str(arg)


def _gemma4_fmt_params(properties: Mapping[str, Any]) -> str:
    meta_keys = {"description", "type", "properties", "required", "nullable"}
    out: list[str] = []
    for key in sorted(properties.keys()):
        if key in meta_keys:
            continue
        val = properties[key]
        if not isinstance(val, Mapping):
            continue
        parts: list[str] = []
        if val.get("description"):
            parts.append(f'description:<|"|>{_escape_dsl_string(str(val["description"]))}<|"|>')
        vtype = val.get("type")
        vtype_u = vtype.upper() if isinstance(vtype, str) else ""
        if "const" in val:
            parts.append(f"const:{_gemma4_fmt_arg(val['const'])}")
        if vtype_u == "STRING" and val.get("enum"):
            parts.append(f"enum:{_gemma4_fmt_arg(val['enum'])}")
        elif vtype_u == "ARRAY" and isinstance(val.get("items"), Mapping) and val["items"]:
            it_parts: list[str] = []
            for ik in sorted(val["items"].keys()):
                iv = val["items"][ik]
                if iv is None:
                    continue
                if ik == "properties" and isinstance(iv, Mapping):
                    it_parts.append(f"properties:{{{_gemma4_fmt_params(iv)}}}")
                elif ik == "required" and isinstance(iv, list):
                    req = ",".join(f'<|"|>{r}<|"|>' for r in iv)
                    it_parts.append(f"required:[{req}]")
                elif ik == "type":
                    tu = iv.upper() if isinstance(iv, str) else [x.upper() for x in iv]
                    it_parts.append(f"type:{_gemma4_fmt_arg(tu)}")
                elif ik in ("anyOf", "oneOf") and isinstance(iv, list):
                    it_parts.append(f"{ik}:{json.dumps(iv, sort_keys=True, separators=(',', ':'))}")
                else:
                    it_parts.append(f"{ik}:{_gemma4_fmt_arg(iv)}")
            parts.append(f"items:{{{','.join(it_parts)}}}")
        elif not vtype_u and ("anyOf" in val or "oneOf" in val):
            ukey = "anyOf" if "anyOf" in val else "oneOf"
            parts.append(f"{ukey}:{json.dumps(val[ukey], sort_keys=True, separators=(',', ':'))}")
        if vtype_u == "OBJECT":
            if isinstance(val.get("properties"), Mapping):
                parts.append(f"properties:{{{_gemma4_fmt_params(val['properties'])}}}")
            if val.get("required"):
                req = ",".join(f'<|"|>{r}<|"|>' for r in val["required"])
                parts.append(f"required:[{req}]")
        if vtype_u:
            parts.append(f'type:<|"|>{vtype_u}<|"|>')
        out.append(f"{key}:{{{','.join(parts)}}}")
    return ",".join(out)


def format_gemma4_tool_declaration(tool: Mapping[str, Any] = GAME_CONTROL_TOOL_SCHEMA) -> str:
    fn = tool.get("function") if isinstance(tool.get("function"), Mapping) else tool
    name = str(fn.get("name") or "")
    if name in FORBIDDEN_ACTION_NAMES:
        raise ValueError(f"Tool name {name!r} is forbidden (no terminate tool).")
    desc = _escape_dsl_string(str(fn.get("description") or ""))
    body = f'declaration:{name}{{description:<|"|>{desc}<|"|>'
    params = fn.get("parameters")
    if isinstance(params, Mapping) and params:
        p_parts: list[str] = []
        if isinstance(params.get("properties"), Mapping):
            p_parts.append(f"properties:{{{_gemma4_fmt_params(params['properties'])}}}")
        if params.get("required"):
            req = ",".join(f'<|"|>{r}<|"|>' for r in params["required"])
            p_parts.append(f"required:[{req}]")
        if params.get("type"):
            p_parts.append(f'type:<|"|>{str(params["type"]).upper()}<|"|>')
        body += f",parameters:{{{','.join(p_parts)}}}"
    body += "}"
    return f"<|tool>{body}<tool|>"


def format_gemma4_tool_call(name: str, args: Mapping[str, Any] | ActionBatch) -> str:
    if name in FORBIDDEN_ACTION_NAMES:
        raise ValueError(f"Tool name {name!r} is forbidden.")
    payload = args.to_dict() if isinstance(args, ActionBatch) else dict(args)
    arg_str = ",".join(f"{k}:{_gemma4_fmt_arg(payload[k], escape_keys=False)}" for k in sorted(payload.keys()))
    return f"<|tool_call>call:{name}{{{arg_str}}}<tool_call|>"


def format_gemma4_tool_response(name: str, response: Any) -> str:
    if isinstance(response, Mapping):
        body = ",".join(
            f"{k}:{_gemma4_fmt_arg(response[k], escape_keys=False)}"
            for k in sorted(response.keys())
            if response[k] is not None
        )
        return f"<|tool_response>response:{name}{{{body}}}<tool_response|>"
    return f"<|tool_response>response:{name}{{value:{_gemma4_fmt_arg(response, escape_keys=False)}}}<tool_response|>"


def _reject_audio_in_messages(messages: Sequence[Mapping[str, Any]]) -> None:
    for msg in messages:
        for bad_key in ("audio", "audio_path", "input_features"):
            if msg.get(bad_key):
                raise ValueError(f"Audio is strictly disabled; found {bad_key!r}.")
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, Mapping) and part.get("type") == "audio":
                    raise ValueError("Audio content part forbidden.")
        elif isinstance(content, str) and "<|audio|>" in content:
            raise ValueError("Audio token <|audio|> forbidden.")


def _validate_image_before_text(content: Sequence[Mapping[str, Any]]) -> None:
    seen_text = False
    for part in content:
        ptype = str(part.get("type") or "")
        if ptype in ("text", "input_text"):
            if str(part.get("text") or "").strip():
                seen_text = True
        elif ptype in ("image", "image_url", "input_image"):
            if seen_text:
                raise ValueError("Image-before-text violation: image part must precede text in user turn.")
            tier = part.get("vision_tier")
            if tier is not None and int(tier) not in SUPPORTED_VISION_TIERS:
                raise ValueError(f"Unsupported vision_tier={tier}; allowed {SUPPORTED_VISION_TIERS}.")


def build_game_turn_messages(
    *,
    system_prompt: str,
    image_data_url: str,
    task_prompt: str,
    visible_hud_note: str,
    state_id: str,
    width: int,
    height: int,
    vision_tier: int = 560,
    history: Sequence[Mapping[str, Any]] = (),
    required_hud_keys: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Build OpenAI/Gemma-4 multimodal messages with image strictly before text."""
    if vision_tier not in SUPPORTED_VISION_TIERS:
        raise ValueError(f"Unsupported vision_tier={vision_tier}; allowed {SUPPORTED_VISION_TIERS}.")
    assert_observable_only(task_prompt, visible_hud_note, required_hud_keys=required_hud_keys)
    user_text = (
        f"state_id: {state_id}\n"
        f"frame_px: {width}x{height} (capture_px)\n"
        f"visible_hud: {visible_hud_note}\n"
        f"task: {task_prompt}"
    )
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt.strip()}]
    messages.extend(dict(m) for m in history)
    messages.append(
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": image_data_url},
                    "vision_tier": vision_tier,
                },
                {"type": "text", "text": user_text},
            ],
        }
    )
    _reject_audio_in_messages(messages)
    return messages


def format_gemma4_messages(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None = (GAME_CONTROL_TOOL_SCHEMA,),
    *,
    bos_token: str = "<bos>",
    enable_thinking: bool = True,
    add_generation_prompt: bool = False,
) -> str:
    """Render Gemma-4 chat/tool prompt without dangling <|tool_response> bugs."""
    assert_natural_thinking_policy(enable_thinking=enable_thinking)
    _reject_audio_in_messages(messages)
    chunks: list[str] = [bos_token, "<|turn>system\n<|think|>\n"]
    remaining = list(messages)
    if remaining and remaining[0].get("role") in ("system", "developer"):
        sys_txt = str(remaining[0].get("content") or "").strip()
        if sys_txt:
            chunks.append(sys_txt)
        remaining = remaining[1:]
    for tool in tools or ():
        chunks.append(format_gemma4_tool_declaration(tool))
    chunks.append("<turn|>\n")

    i = 0
    prev_type: str | None = None
    while i < len(remaining):
        msg = remaining[i]
        role = str(msg.get("role") or "")
        if role == "tool":
            tname = str(msg.get("name") or GAME_CONTROL_TOOL_NAME)
            chunks.append(format_gemma4_tool_response(tname, msg.get("content", {})))
            prev_type = "tool_response"
            i += 1
            continue
        g_role = "model" if role == "assistant" else role
        chunks.append(f"<|turn>{g_role}\n")
        if g_role == "model":
            thinking = str(msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
            content = msg.get("content")
            clean_text = ""
            if isinstance(content, str):
                clean_text = content.strip()
            elif isinstance(content, list):
                clean_text = "".join(
                    str(p.get("text") or "") for p in content if isinstance(p, Mapping) and p.get("type") in ("text", "input_text")
                ).strip()
            if thinking:
                chunks.append(f"<|channel>thought\n{thinking}\n<channel|>")
            tool_calls = msg.get("tool_calls") or []
            for tc in tool_calls:
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                tname = str(fn.get("name") or GAME_CONTROL_TOOL_NAME)
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    parsed_args = loads_strict_json(raw_args)
                    if not isinstance(parsed_args, Mapping):
                        raise ValueError("tool_call arguments string must decode to a JSON object.")
                    raw_args = parsed_args
                chunks.append(format_gemma4_tool_call(tname, raw_args or {}))
                prev_type = "tool_call"
            if clean_text:
                chunks.append(clean_text)
                prev_type = "text"
            # Never emit a dangling unclosed <|tool_response> after tool_calls (NOCA 1.2 bug).
            chunks.append("<turn|>\n")
        else:
            content = msg.get("content")
            if isinstance(content, str):
                chunks.append(content.strip())
                prev_type = "text"
            elif isinstance(content, list):
                _validate_image_before_text(content)
                for part in content:
                    if not isinstance(part, Mapping):
                        continue
                    ptype = str(part.get("type") or "")
                    if ptype in ("image", "image_url", "input_image"):
                        chunks.append("<|image|>")
                        prev_type = "image"
                    elif ptype in ("text", "input_text"):
                        txt = str(part.get("text") or "").strip()
                        if txt:
                            chunks.append(txt)
                            prev_type = "text"
            chunks.append("<turn|>\n")
        i += 1
    if add_generation_prompt and prev_type != "tool_response":
        chunks.append("<|turn>model\n")
    return "".join(chunks)


def build_supervised_loss_mask(
    input_ids: Sequence[int],
    *,
    tokenizer: Any,
    supervise_tool_response_body: bool = False,
) -> list[int]:
    """Build SFT labels supervising model turns and <|tool_response> delimiters.

    Unlike NOCA 1.1/1.2 gemma4_compat.py:984-1015, <|tool_response> and
    <tool_response|> tokens are NEVER masked to -100.
    """
    ids = [int(x) for x in input_ids]
    labels = [-100] * len(ids)
    t_start = list(tokenizer.encode("<|turn>model\n", add_special_tokens=False))
    t_end = list(tokenizer.encode("<turn|>", add_special_tokens=False))
    tr_start = list(tokenizer.encode("<|tool_response>", add_special_tokens=False))
    tr_end = list(tokenizer.encode("<tool_response|>", add_special_tokens=False))

    def _matches(pos: int, pat: list[int]) -> bool:
        return bool(pat) and pos + len(pat) <= len(ids) and ids[pos : pos + len(pat)] == pat

    in_model = False
    in_tr = False
    pos = 0
    while pos < len(ids):
        if _matches(pos, tr_start):
            # Explicitly supervise <|tool_response> delimiter regardless of turn context.
            for k in range(len(tr_start)):
                labels[pos + k] = ids[pos + k]
            in_tr = True
            pos += len(tr_start)
            continue
        if in_tr:
            if _matches(pos, tr_end):
                for k in range(len(tr_end)):
                    labels[pos + k] = ids[pos + k]
                in_tr = False
                pos += len(tr_end)
                continue
            if supervise_tool_response_body and ids[pos] not in (
                GEMMA4_BOI_TOKEN_ID,
                GEMMA4_IMAGE_TOKEN_ID,
                GEMMA4_EOI_TOKEN_ID,
            ):
                labels[pos] = ids[pos]
            pos += 1
            continue
        if not in_model:
            if _matches(pos, t_start):
                in_model = True
                pos += len(t_start)
                continue
            pos += 1
            continue
        if _matches(pos, t_end):
            for k in range(len(t_end)):
                labels[pos + k] = ids[pos + k]
            in_model = False
            pos += len(t_end)
            continue
        if ids[pos] not in (GEMMA4_BOI_TOKEN_ID, GEMMA4_IMAGE_TOKEN_ID, GEMMA4_EOI_TOKEN_ID):
            labels[pos] = ids[pos]
        pos += 1
    return labels


class DuplicateKeyError(ValueError):
    """Raised when a JSON or Gemma-4 DSL object contains duplicate keys."""


def _no_dup_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise DuplicateKeyError(f"Duplicate key {k!r} rejected.")
        out[k] = v
    return out


def loads_strict_json(raw: str) -> Any:
    return json.loads(raw, object_pairs_hook=_no_dup_pairs_hook)


class _GemmaDslParser:
    """Strict recursive-descent parser for Gemma-4 tool-call DSL objects."""

    def __init__(self, text: str) -> None:
        self.s = text
        self.n = len(text)
        self.i = 0

    def _ws(self) -> None:
        while self.i < self.n and self.s[self.i] in " \t\r\n":
            self.i += 1

    def parse(self) -> Any:
        self._ws()
        val = self._value()
        self._ws()
        if self.i != self.n:
            raise ValueError(f"Unexpected trailing characters at offset {self.i}: {self.s[self.i:self.i + 20]!r}")
        return val

    def _value(self) -> Any:
        self._ws()
        if self.i >= self.n:
            raise ValueError("Unexpected end of Gemma-4 DSL input.")
        if self.s.startswith('<|"|>', self.i):
            return self._dsl_string()
        ch = self.s[self.i]
        if ch == "{":
            return self._object()
        if ch == "[":
            return self._array()
        if ch == '"':
            return self._json_string()
        if self.s.startswith("true", self.i) and self._is_delim(self.i + 4):
            self.i += 4
            return True
        if self.s.startswith("false", self.i) and self._is_delim(self.i + 5):
            self.i += 5
            return False
        if self.s.startswith("null", self.i) and self._is_delim(self.i + 4):
            self.i += 4
            return None
        return self._number()

    def _is_delim(self, pos: int) -> bool:
        return pos >= self.n or self.s[pos] in " \t\r\n,}]"

    def _dsl_string(self) -> str:
        self.i += 5
        start = self.i
        while self.i < self.n:
            if self.s.startswith('<|"|>', self.i) and (self.i == start or self.s[self.i - 1] != "\\"):
                raw = self.s[start : self.i]
                self.i += 5
                return _unescape_dsl_string(raw)
            self.i += 1
        raise ValueError('Unterminated Gemma-4 <|"|> string.')

    def _json_string(self) -> str:
        dec = json.JSONDecoder()
        val, end = dec.raw_decode(self.s, self.i)
        if _CONTROL_CHAR_RE.search(val):
            raise ValueError("Control character inside quoted string.")
        self.i = end
        return val

    def _object(self) -> dict[str, Any]:
        self.i += 1
        out: dict[str, Any] = {}
        self._ws()
        if self.i < self.n and self.s[self.i] == "}":
            self.i += 1
            return out
        while True:
            self._ws()
            if self.s.startswith('<|"|>', self.i):
                key = self._dsl_string()
            elif self.i < self.n and self.s[self.i] == '"':
                key = self._json_string()
            else:
                kstart = self.i
                while self.i < self.n and (self.s[self.i].isalnum() or self.s[self.i] == "_"):
                    self.i += 1
                key = self.s[kstart : self.i]
                if not key:
                    raise ValueError(f"Expected object key at offset {self.i}.")
            self._ws()
            if self.i >= self.n or self.s[self.i] != ":":
                raise ValueError(f"Expected ':' after key {key!r} at offset {self.i}.")
            self.i += 1
            if key in out:
                raise DuplicateKeyError(f"Duplicate key {key!r} in tool arguments.")
            out[key] = self._value()
            self._ws()
            if self.i < self.n and self.s[self.i] == ",":
                self.i += 1
                continue
            if self.i < self.n and self.s[self.i] == "}":
                self.i += 1
                return out
            raise ValueError(f"Expected ',' or '}}' at offset {self.i}.")

    def _array(self) -> list[Any]:
        self.i += 1
        out: list[Any] = []
        self._ws()
        if self.i < self.n and self.s[self.i] == "]":
            self.i += 1
            return out
        while True:
            out.append(self._value())
            self._ws()
            if self.i < self.n and self.s[self.i] == ",":
                self.i += 1
                continue
            if self.i < self.n and self.s[self.i] == "]":
                self.i += 1
                return out
            raise ValueError(f"Expected ',' or ']' at offset {self.i}.")

    def _number(self) -> int | float:
        start = self.i
        if self.i < self.n and self.s[self.i] == "-":
            self.i += 1
        while self.i < self.n and self.s[self.i].isdigit():
            self.i += 1
        is_float = False
        if self.i < self.n and self.s[self.i] == ".":
            is_float = True
            self.i += 1
            while self.i < self.n and self.s[self.i].isdigit():
                self.i += 1
        if self.i < self.n and self.s[self.i] in "eE":
            is_float = True
            self.i += 1
            if self.i < self.n and self.s[self.i] in "+-":
                self.i += 1
            while self.i < self.n and self.s[self.i].isdigit():
                self.i += 1
        token = self.s[start : self.i]
        if not token or token in ("-", ".", "-."):
            raise ValueError(f"Invalid literal near offset {start}: {self.s[start:start + 16]!r}")
        return float(token) if is_float else int(token)


def parse_gemma4_args_dsl(raw_body: str) -> dict[str, Any]:
    """Parse either Gemma-4 DSL `{k:<|"|>v<|"|>}` or strict JSON object."""
    body = raw_body.strip()
    if body.startswith("{") and '<|"|>' not in body:
        try:
            obj = loads_strict_json(body)
        except DuplicateKeyError:
            raise
        except json.JSONDecodeError:
            obj = _GemmaDslParser(body).parse()
    else:
        obj = _GemmaDslParser(body).parse()
    if not isinstance(obj, dict):
        raise ValueError(f"Tool arguments must decode to an object, got {type(obj).__name__}.")
    return obj


@dataclass(frozen=True)
class ParsedToolCall:
    name: str
    raw_args: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ParsedTurn:
    reasoning: str
    content: str
    tool_calls: tuple[ParsedToolCall, ...]
    action_batch: ActionBatch | None
    ok: bool
    error_code: str | None = None
    error_message: str | None = None
    retry_hint: str | None = None
    unclosed_think: bool = False
    dup_channel: bool = False
    has_tool_response_leak: bool = False
    loop_detected: bool = False
    loop_reason: str = ""
    extra_meta: dict[str, Any] = field(default_factory=dict)

    def to_retry_tool_response(self, *, expected_state_id: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": False,
            "error_code": self.error_code or "parse_error",
            "error": self.error_message or "Malformed game_control turn.",
            "hint": self.retry_hint or "Emit <|channel>thought...<channel|><|tool_call>call:game_control{state_id:...,ticks:[...]}<tool_call|>.",
        }
        if expected_state_id:
            payload["expected_state_id"] = expected_state_id
        return payload


def parse_gemma4_response(
    raw: str,
    *,
    width: int | None = None,
    height: int | None = None,
    expected_state_id: str | None = None,
    require_tool_call: bool = True,
) -> ParsedTurn:
    """Safely parse Gemma-4 thought + game_control tool call with crisp retry hints."""
    text = raw or ""
    loop_hit, loop_reason = detect_repetition_loop(text)
    has_tr_leak = "<|tool_response>" in text or "<tool_response|>" in text
    thought_parts: list[str] = []
    content_parts: list[str] = []
    calls: list[ParsedToolCall] = []
    unclosed_think = False
    channel_count = 0

    i = 0
    n = len(text)
    while i < n:
        if text.startswith("<|channel>thought", i):
            channel_count += 1
            i += len("<|channel>thought")
            if i < n and text[i] == "\n":
                i += 1
            end = text.find("<channel|>", i)
            if end == -1:
                unclosed_think = True
                thought_parts.append(text[i:])
                i = n
            else:
                thought_parts.append(text[i:end])
                i = end + len("<channel|>")
            continue
        if text.startswith("<|tool_call>call:", i):
            i += len("<|tool_call>call:")
            brace = text.find("{", i)
            end = text.find("<tool_call|>", i)
            if brace == -1 or end == -1 or brace >= end:
                return ParsedTurn(
                    reasoning="".join(thought_parts).strip(),
                    content="".join(content_parts).strip(),
                    tool_calls=tuple(calls),
                    action_batch=None,
                    ok=False,
                    error_code="malformed_tool_call",
                    error_message="Incomplete <|tool_call> block or missing braces.",
                    retry_hint="Close the call with }<tool_call|>.",
                    unclosed_think=unclosed_think,
                    dup_channel=channel_count > 1,
                    has_tool_response_leak=has_tr_leak,
                    loop_detected=loop_hit,
                    loop_reason=loop_reason,
                )
            name = text[i:brace].strip()
            raw_body = text[brace:end]
            try:
                args = parse_gemma4_args_dsl(raw_body)
            except DuplicateKeyError as exc:
                return ParsedTurn(
                    reasoning="".join(thought_parts).strip(),
                    content="".join(content_parts).strip(),
                    tool_calls=tuple(calls),
                    action_batch=None,
                    ok=False,
                    error_code="duplicate_key",
                    error_message=str(exc),
                    retry_hint="Remove duplicate keys from game_control arguments.",
                    unclosed_think=unclosed_think,
                    dup_channel=channel_count > 1,
                    has_tool_response_leak=has_tr_leak,
                    loop_detected=loop_hit,
                    loop_reason=loop_reason,
                )
            except ValueError as exc:
                return ParsedTurn(
                    reasoning="".join(thought_parts).strip(),
                    content="".join(content_parts).strip(),
                    tool_calls=tuple(calls),
                    action_batch=None,
                    ok=False,
                    error_code="invalid_args_syntax",
                    error_message=str(exc),
                    retry_hint="Emit valid Gemma-4 DSL or JSON object with no unescaped control chars.",
                    unclosed_think=unclosed_think,
                    dup_channel=channel_count > 1,
                    has_tool_response_leak=has_tr_leak,
                    loop_detected=loop_hit,
                    loop_reason=loop_reason,
                )
            calls.append(ParsedToolCall(name=name, raw_args=raw_body, args=args))
            i = end + len("<tool_call|>")
            continue
        if text.startswith("<turn|>", i) or text.startswith("<eos>", i):
            break
        if text.startswith("<|tool_response>", i) or text.startswith("<tool_response|>", i):
            break
        content_parts.append(text[i])
        i += 1

    reasoning = "".join(thought_parts).strip()
    content = "".join(content_parts).strip()
    dup_channel = channel_count > 1

    if loop_hit:
        return ParsedTurn(
            reasoning=reasoning,
            content=content,
            tool_calls=tuple(calls),
            action_batch=None,
            ok=False,
            error_code="repetition_loop",
            error_message=f"Repetition loop detected ({loop_reason}).",
            retry_hint="Break the loop and emit one valid game_control call for the current frame.",
            unclosed_think=unclosed_think,
            dup_channel=dup_channel,
            has_tool_response_leak=has_tr_leak,
            loop_detected=True,
            loop_reason=loop_reason,
        )
    if has_tr_leak:
        return ParsedTurn(
            reasoning=reasoning,
            content=content,
            tool_calls=tuple(calls),
            action_batch=None,
            ok=False,
            error_code="tool_response_leak",
            error_message="Model output leaked <|tool_response> delimiter.",
            retry_hint="Stop immediately after <tool_call|>; never emit <|tool_response>.",
            unclosed_think=unclosed_think,
            dup_channel=dup_channel,
            has_tool_response_leak=True,
        )
    if not calls:
        if not require_tool_call:
            return ParsedTurn(
                reasoning=reasoning,
                content=content,
                tool_calls=(),
                action_batch=None,
                ok=True,
                unclosed_think=unclosed_think,
                dup_channel=dup_channel,
            )
        return ParsedTurn(
            reasoning=reasoning,
            content=content,
            tool_calls=(),
            action_batch=None,
            ok=False,
            error_code="missing_tool_call",
            error_message="No <|tool_call> found in assistant turn.",
            retry_hint=f"Emit <|tool_call>call:{GAME_CONTROL_TOOL_NAME}{{state_id:...,ticks:[...]}}<tool_call|>.",
            unclosed_think=unclosed_think,
            dup_channel=dup_channel,
        )
    if len(calls) > 1:
        return ParsedTurn(
            reasoning=reasoning,
            content=content,
            tool_calls=tuple(calls),
            action_batch=None,
            ok=False,
            error_code="multiple_tool_calls",
            error_message=f"Expected 1 game_control call per frame, got {len(calls)}.",
            retry_hint="Combine sequential actions inside one game_control call using ticks (1..16).",
            unclosed_think=unclosed_think,
            dup_channel=dup_channel,
        )
    call = calls[0]
    if call.name in FORBIDDEN_ACTION_NAMES:
        return ParsedTurn(
            reasoning=reasoning,
            content=content,
            tool_calls=tuple(calls),
            action_batch=None,
            ok=False,
            error_code="forbidden_terminate",
            error_message=f"Tool {call.name!r} is forbidden.",
            retry_hint="There is no terminate tool; use game_control until the game ends.",
            unclosed_think=unclosed_think,
            dup_channel=dup_channel,
        )
    if call.name != GAME_CONTROL_TOOL_NAME:
        return ParsedTurn(
            reasoning=reasoning,
            content=content,
            tool_calls=tuple(calls),
            action_batch=None,
            ok=False,
            error_code="unknown_tool",
            error_message=f"Unknown tool {call.name!r}.",
            retry_hint=f"Use {GAME_CONTROL_TOOL_NAME!r} only.",
            unclosed_think=unclosed_think,
            dup_channel=dup_channel,
        )
    if width is not None and height is not None:
        try:
            batch = validate_game_control_args(
                call.args,
                width=width,
                height=height,
                expected_state_id=expected_state_id,
            )
        except ProtocolValidationError as exc:
            return ParsedTurn(
                reasoning=reasoning,
                content=content,
                tool_calls=tuple(calls),
                action_batch=None,
                ok=False,
                error_code=exc.code,
                error_message=exc.message,
                retry_hint=exc.hint,
                unclosed_think=unclosed_think,
                dup_channel=dup_channel,
            )
        return ParsedTurn(
            reasoning=reasoning,
            content=content,
            tool_calls=tuple(calls),
            action_batch=batch,
            ok=True,
            unclosed_think=unclosed_think,
            dup_channel=dup_channel,
        )
    return ParsedTurn(
        reasoning=reasoning,
        content=content,
        tool_calls=tuple(calls),
        action_batch=None,
        ok=True,
        unclosed_think=unclosed_think,
        dup_channel=dup_channel,
    )
