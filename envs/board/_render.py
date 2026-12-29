"""Shared Pillow rendering helpers for board and puzzle environments."""

from __future__ import annotations

from functools import lru_cache
import io
import os

from PIL import Image, ImageDraw, ImageFont

_BOLD_FONT_CANDIDATES: tuple[str, ...] = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/System/Library/Fonts/Menlo.ttc",
)

_REGULAR_FONT_CANDIDATES: tuple[str, ...] = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/System/Library/Fonts/Menlo.ttc",
)

_MONO_FONT_CANDIDATES: tuple[str, ...] = (
    "/System/Library/Fonts/Menlo.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
)


@lru_cache(maxsize=64)
def load_font(size: int, *, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _MONO_FONT_CANDIDATES if mono else (_BOLD_FONT_CANDIDATES if bold else _REGULAR_FONT_CANDIDATES)
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> None:
    x0, y0, x1, y1 = box
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    draw.text((cx, cy), text, font=font, fill=fill, anchor="mm")


def encode_png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def draw_hud_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    title: str,
    rows: list[tuple[str, str, tuple[int, int, int] | None]],
    footer: str | None = None,
    bg: tuple[int, int, int] = (24, 29, 39),
    border: tuple[int, int, int] = (58, 68, 86),
    title_color: tuple[int, int, int] = (241, 245, 249),
    label_color: tuple[int, int, int] = (148, 163, 184),
    value_color: tuple[int, int, int] = (248, 250, 252),
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle((x0, y0, x1, y1), radius=10, fill=bg, outline=border, width=2)
    f_title = load_font(18, bold=True)
    f_label = load_font(12, bold=True)
    f_value = load_font(16, bold=True, mono=True)
    f_footer = load_font(11, bold=False)

    draw.text((x0 + 12, y0 + 12), title, font=f_title, fill=title_color)
    draw.line((x0 + 10, y0 + 38, x1 - 10, y0 + 38), fill=border, width=1)

    y = y0 + 48
    step = min(44, max(32, (y1 - y - (36 if footer else 10)) // max(1, len(rows))))
    for label, val, accent in rows:
        draw.text((x0 + 12, y), label, font=f_label, fill=label_color)
        draw.text((x0 + 12, y + 14), val, font=f_value, fill=accent or value_color)
        y += step

    if footer:
        draw.line((x0 + 10, y1 - 44, x1 - 10, y1 - 44), fill=border, width=1)
        draw.text((x0 + 12, y1 - 36), footer, font=f_footer, fill=label_color)
