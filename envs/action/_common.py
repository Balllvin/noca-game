"""Shared rendering, font, and observable-HUD helpers for action envs."""

from __future__ import annotations

import io
import os
import re
from collections.abc import Iterable
from functools import lru_cache

from PIL import Image, ImageFont

# Disallow asking for hidden state unless visibly rendered in the frame's HUD.
_HIDDEN_HUD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hp", re.compile(r"\b(?:hp|health(?:\s+points?)?)\b", re.IGNORECASE)),
    ("armor", re.compile(r"\b(?:armor|armour|kevlar|helmet\s+value)\b", re.IGNORECASE)),
    ("ammo", re.compile(r"\b(?:ammo|ammunition|mag(?:azine)?(?:\s+count)?|bullets?\s+left|reserve\s+ammo)\b", re.IGNORECASE)),
    ("kills", re.compile(r"\b(?:kills?|kill\s+count|frags?)\b", re.IGNORECASE)),
    ("score", re.compile(r"\b(?:score(?:\s+t\s*/\s*ct)?|team\s+score|match\s+score)\b", re.IGNORECASE)),
    ("position_xyz", re.compile(r"(?:\bpos(?:ition)?\s*\(\s*(?:xyz|x\s*,\s*y(?:\s*,\s*z)?)\s*\)|\bworld\s+coord(?:inate)?s?\b|\bxyz\s+(?:pos|coord|position)\b|\bplayer\s+position\s+xyz\b)", re.IGNORECASE)),
    ("velocity", re.compile(r"\b(?:exact\s+)?vel(?:ocity)?\s*(?:vector|\(\s*vx)\b", re.IGNORECASE)),
    ("money", re.compile(r"\b(?:money|cash|economy|\$\s*balance)\b", re.IGNORECASE)),
    ("round_timer", re.compile(r"\b(?:exact\s+)?round\s+timer\b", re.IGNORECASE)),
    ("radar_hidden", re.compile(r"\b(?:hidden\s+enem(?:y|ies)|off[- ]?screen\s+enem(?:y|ies)|behind\s+wall\s+pos)\b", re.IGNORECASE)),
)

_NO_HUD_MARKER = re.compile(
    r"\bno\s+hud(?:\s+rendered)?\b|\bhud\s+not\s+rendered\b|\bunrendered\s+hud\b|\bhud\s+cropped\b",
    re.IGNORECASE,
)

_FONT_CANDIDATES: dict[tuple[bool, bool], tuple[str, ...]] = {
    (True, False): (
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Monaco.ttf",
        "/System/Library/Fonts/Supplemental/PTMono.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ),
    (True, True): (
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    ),
    (False, False): (
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ),
    (False, True): (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ),
}


@lru_cache(maxsize=64)
def load_font(size: int, mono: bool = False, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp cross-platform TrueType font with Pillow default fallback."""
    for path in _FONT_CANDIDATES[(mono, bold)]:
        if not os.path.exists(path):
            continue
        index = 1 if (bold and (path.endswith("Menlo.ttc") or path.endswith("HelveticaNeue.ttc"))) else 0
        try:
            return ImageFont.truetype(path, size=size, index=index)
        except OSError:
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def encode_png(image: Image.Image) -> bytes:
    """Encode a PIL RGB image to PNG bytes deterministically."""
    buf = io.BytesIO()
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def lint_observable_text(
    text: str,
    visible_fields: Iterable[str],
    *,
    hud_rendered: bool = True,
) -> tuple[bool, list[str]]:
    """Verify prompt/label text never asks for HUD fields absent from the rendered frame."""
    visible = {f.strip().lower() for f in visible_fields}
    violations: list[str] = []
    no_hud = (not hud_rendered) or bool(_NO_HUD_MARKER.search(text))
    for field, pat in _HIDDEN_HUD_PATTERNS:
        if pat.search(text) and (no_hud or field not in visible):
            violations.append(field)
    if no_hud and re.search(r"\b(?:hud|side\s*=)\b", text, re.IGNORECASE) and not violations:
        # Catch generic "(no HUD rendered)" queries even when phrased without standard keywords.
        if _NO_HUD_MARKER.search(text):
            violations.append("no_hud_marker")
    return (len(violations) == 0, violations)


def text_size(draw, text: str, font) -> tuple[int, int]:
    """Measure rendered pixel width and height for Pillow >= 10."""
    bbox = draw.textbbox((0, 0), text, font=font)
    return (bbox[2] - bbox[0], bbox[3] - bbox[1])
