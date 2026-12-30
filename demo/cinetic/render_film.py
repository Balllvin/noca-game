#!/usr/bin/env python3
"""Cinetic Studio 3.1 launch film renderer for NOCA Game (1920x1080 @ 60 fps, 30.20 s).

Uses real Cinetic Studio modules (lettering.py, kinetic.py, fx.py) with live
verified gameplay traces recorded from /Users/alvin/src/noca-game (incl. Stockfish 18).
Supports:
  --proof   Render key frames + transition mid-frames to /tmp/cinetic-noca/proofs/
  --encode  Render all 1,812 frames piped directly to ffmpeg + mux mix.wav
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
import skia as sk

# Workaround: skia-python 144.1 Font.getPaths(ids) silently drops space glyphs.
# Per-glyph getPath(id) preserves 1:1 indexing with HarfBuzz glyph_positions.
sk.Font.getPaths = lambda self, ids: [self.getPath(int(gid)) for gid in ids]  # type: ignore[method-assign]

CINETIC_SCRIPTS = "/tmp/cinetic/skills/cinetic-studio/scripts"
sys.path.insert(0, CINETIC_SCRIPTS)

import fx
import kinetic as kt
import lettering as lt

W, H = 1920, 1080
FPS = 60
TOTAL_FRAMES = 1812  # 30.20 s (18 bars @ 150 BPM + 1.40 s clean final hold)

TRACE_PATH = Path("/tmp/cinetic-noca/trace.json")
MIX_WAV = Path("/tmp/cinetic-noca/mix.wav")
OUT_MP4 = Path("/Users/alvin/src/noca-game/demo/noca_game_demo.mp4")
PROOF_DIR = Path("/tmp/cinetic-noca/proofs")

FONT_DISPLAY = "/Users/alvin/Library/Fonts/InterDisplay-Medium.otf"
FONT_MED = "/Users/alvin/Library/Fonts/Inter-Medium.otf"
FONT_REG = "/Users/alvin/Library/Fonts/Inter-Regular.otf"
FONT_MONO = "/System/Library/Fonts/SFNSMono.ttf"

# Restrained Editorial Palette (Light Paper <-> Cinema Obsidian + single Vermilion accent)
PAPER_RGB = (244, 242, 236)   # #F4F2EC
INK_RGB = (16, 17, 22)        # #101116
STAGE_RGB = (11, 12, 16)      # #0B0C10
ACCENT_RGB = (240, 78, 35)    # #F04E23 electric vermilion
WHITE_RGB = (250, 249, 246)
SLATE_LIGHT = (92, 96, 107)   # #5C606B on paper
SLATE_DARK = (156, 163, 176)  # #9CA3B0 on obsidian

def argb(rgb: tuple[int, int, int], a: int = 255) -> int:
    return (int(a) << 24) | (int(rgb[0]) << 16) | (int(rgb[1]) << 8) | int(rgb[2])

PAPER = argb(PAPER_RGB)
INK = argb(INK_RGB)
STAGE = argb(STAGE_RGB)
ACCENT = argb(ACCENT_RGB)
WHITE = argb((250, 249, 246))
MUTED_L = argb(SLATE_LIGHT)
MUTED_D = argb(SLATE_DARK)


# ---------- Easing & Springs ----------

def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def ease_out_expo(t: float) -> float:
    t = clamp(t)
    return 1.0 if t >= 1.0 else 1.0 - 2.0 ** (-10.0 * t)

def ease_out_quint(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 5

def ease_in_out_quint(t: float) -> float:
    t = clamp(t)
    return 16.0 * t**5 if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 5) / 2.0

def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3

def spring_overshoot(t: float, freq: float = 10.0, damp: float = 7.5) -> float:
    """Critically/slightly underdamped step response from 0 -> 1."""
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return 1.0 - math.exp(-damp * t) * math.cos(freq * t)

def surface_to_rgb(surf: sk.Surface) -> np.ndarray:
    img = surf.makeImageSnapshot()
    arr = np.asarray(img)
    if img.colorType() == sk.ColorType.kBGRA_8888_ColorType:
        return cv.cvtColor(arr, cv.COLOR_BGRA2RGB)
    return cv.cvtColor(arr, cv.COLOR_RGBA2RGB)

def draw_on_surface(bg_rgb: tuple[int, int, int], fn) -> np.ndarray:
    surf = sk.Surface(W, H)
    c = surf.getCanvas()
    c.clear(argb(bg_rgb))
    fn(c)
    return surface_to_rgb(surf)

def draw_text(c: sk.Canvas, font_file: str, text: str, size: float, x: float, y: float,
              color: int, *, align: float = 0.0, center_ink: bool = False, tracking: float = -0.02):
    run = lt.shape(font_file, text, tracking=tracking).place(size, x, y, align=align, center_ink=center_ink)
    p = sk.Paint(AntiAlias=True, Color=color)
    c.drawPath(run.path, p)
    return run

def draw_cursor(c: sk.Canvas, x: float, y: float, *, scale: float = 1.0, down: bool = False,
                light: bool = True, click_ring: float = -1.0):
    """Minimal geometric precision arrow cursor + optional vermilion contact ring."""
    if 0.0 <= click_ring < 1.0:
        r = 10.0 + 42.0 * ease_out_cubic(click_ring)
        a = int(220 * (1.0 - click_ring) ** 1.6)
        rp = sk.Paint(AntiAlias=True, Color=argb(ACCENT_RGB, a), Style=sk.Paint.kStroke_Style, StrokeWidth=2.5)
        c.drawCircle(x, y, r, rp)
    s = scale * (0.86 if down else 1.0)
    c.save()
    c.translate(x, y)
    c.scale(s, s)
    path = sk.Path()
    path.moveTo(0, 0)
    path.lineTo(0, 26)
    path.lineTo(7, 20)
    path.lineTo(13, 30)
    path.lineTo(17, 28)
    path.lineTo(11, 18)
    path.lineTo(19, 17)
    path.close()
    # Soft shadow
    sh = sk.Paint(AntiAlias=True, Color=argb((0, 0, 0), 70))
    sh.setMaskFilter(sk.MaskFilter.MakeBlur(sk.kNormal_BlurStyle, 4.0))
    c.save()
    c.translate(2, 3)
    c.drawPath(path, sh)
    c.restore()
    fill = WHITE if not light else INK
    stroke = INK if not light else WHITE
    c.drawPath(path, sk.Paint(AntiAlias=True, Color=fill))
    c.drawPath(path, sk.Paint(AntiAlias=True, Color=stroke, Style=sk.Paint.kStroke_Style,
                              StrokeWidth=2.0, StrokeJoin=sk.Paint.kRound_Join))
    c.restore()


# ---------- Precomputed Chess Staunton Vector Sprites (4x crisp) ----------

@lru_cache(maxsize=32)
def chess_sprite(piece: str, size: int = 104) -> sk.Image:
    is_w = piece.isupper()
    pt = piece.lower()
    ss = 3
    px = size * ss
    surf = sk.Surface(px, px)
    c = surf.getCanvas()
    c.clear(0)
    c.scale(px, px)

    fill_c = argb((252, 250, 245)) if is_w else argb((28, 31, 39))
    edge_c = argb((28, 31, 39)) if is_w else argb((232, 230, 224))
    inner_c = argb((28, 31, 39), 110) if is_w else argb((232, 230, 224), 100)
    fp = sk.Paint(AntiAlias=True, Color=fill_c)
    ep = sk.Paint(AntiAlias=True, Color=edge_c, Style=sk.Paint.kStroke_Style, StrokeWidth=0.032,
                  StrokeJoin=sk.Paint.kRound_Join, StrokeCap=sk.Paint.kRound_Cap)
    ip = sk.Paint(AntiAlias=True, Color=inner_c, Style=sk.Paint.kStroke_Style, StrokeWidth=0.022,
                  StrokeCap=sk.Paint.kRound_Cap)

    def poly(pts):
        p = sk.Path()
        p.moveTo(*pts[0])
        for q in pts[1:]:
            p.lineTo(*q)
        p.close()
        c.drawPath(p, fp)
        c.drawPath(p, ep)

    def base():
        poly([(0.19, 0.87), (0.81, 0.87), (0.76, 0.78), (0.24, 0.78)])
        r = sk.Rect.MakeLTRB(0.15, 0.85, 0.85, 0.915)
        c.drawRoundRect(r, 0.02, 0.02, fp)
        c.drawRoundRect(r, 0.02, 0.02, ep)

    if pt == "p":
        base()
        poly([(0.34, 0.78), (0.66, 0.78), (0.57, 0.49), (0.43, 0.49)])
        c.drawOval(sk.Rect.MakeLTRB(0.35, 0.43, 0.65, 0.51), fp)
        c.drawOval(sk.Rect.MakeLTRB(0.35, 0.43, 0.65, 0.51), ep)
        c.drawCircle(0.50, 0.31, 0.145, fp)
        c.drawCircle(0.50, 0.31, 0.145, ep)
    elif pt == "r":
        base()
        poly([(0.29, 0.78), (0.71, 0.78), (0.66, 0.37), (0.34, 0.37)])
        poly([(0.24, 0.38), (0.24, 0.18), (0.35, 0.18), (0.35, 0.26), (0.445, 0.26), (0.445, 0.18),
              (0.555, 0.18), (0.555, 0.26), (0.65, 0.26), (0.65, 0.18), (0.76, 0.18), (0.76, 0.38)])
        c.drawLine(0.32, 0.44, 0.68, 0.44, ip)
    elif pt == "n":
        base()
        p = sk.Path()
        p.moveTo(0.28, 0.78)
        p.cubicTo(0.28, 0.56, 0.37, 0.44, 0.44, 0.38)
        p.lineTo(0.27, 0.43)
        p.cubicTo(0.20, 0.42, 0.19, 0.33, 0.27, 0.28)
        p.lineTo(0.41, 0.20)
        p.lineTo(0.43, 0.11)
        p.lineTo(0.51, 0.18)
        p.cubicTo(0.70, 0.20, 0.79, 0.37, 0.74, 0.78)
        p.close()
        c.drawPath(p, fp)
        c.drawPath(p, ep)
        c.drawCircle(0.39, 0.29, 0.025, sk.Paint(AntiAlias=True, Color=edge_c))
        c.drawLine(0.57, 0.25, 0.65, 0.46, ip)
    elif pt == "b":
        base()
        poly([(0.32, 0.78), (0.68, 0.78), (0.58, 0.49), (0.42, 0.49)])
        p = sk.Path()
        p.moveTo(0.50, 0.18)
        p.cubicTo(0.68, 0.30, 0.68, 0.45, 0.58, 0.50)
        p.lineTo(0.42, 0.50)
        p.cubicTo(0.32, 0.45, 0.32, 0.30, 0.50, 0.18)
        p.close()
        c.drawPath(p, fp)
        c.drawPath(p, ep)
        c.drawCircle(0.50, 0.145, 0.045, fp)
        c.drawCircle(0.50, 0.145, 0.045, ep)
        c.drawLine(0.44, 0.38, 0.56, 0.29, ip)
    elif pt == "q":
        base()
        poly([(0.29, 0.78), (0.71, 0.78), (0.63, 0.46), (0.37, 0.46)])
        poly([(0.37, 0.46), (0.19, 0.27), (0.34, 0.39), (0.37, 0.21), (0.50, 0.38),
              (0.63, 0.21), (0.66, 0.39), (0.81, 0.27), (0.63, 0.46)])
        for cx, cy in [(0.19, 0.24), (0.37, 0.18), (0.50, 0.155), (0.63, 0.18), (0.81, 0.24)]:
            c.drawCircle(cx, cy, 0.038, fp)
            c.drawCircle(cx, cy, 0.038, ep)
    elif pt == "k":
        base()
        poly([(0.29, 0.78), (0.71, 0.78), (0.64, 0.45), (0.36, 0.45)])
        p = sk.Path()
        p.moveTo(0.36, 0.45)
        p.cubicTo(0.18, 0.37, 0.20, 0.19, 0.41, 0.22)
        p.cubicTo(0.46, 0.23, 0.49, 0.29, 0.50, 0.32)
        p.cubicTo(0.51, 0.29, 0.54, 0.23, 0.59, 0.22)
        p.cubicTo(0.80, 0.19, 0.82, 0.37, 0.64, 0.45)
        p.close()
        c.drawPath(p, fp)
        c.drawPath(p, ep)
        cp = sk.Paint(AntiAlias=True, Color=edge_c, Style=sk.Paint.kStroke_Style, StrokeWidth=0.048, StrokeCap=sk.Paint.kRound_Cap)
        c.drawLine(0.50, 0.06, 0.50, 0.24, cp)
        c.drawLine(0.40, 0.135, 0.60, 0.135, cp)
        c.drawLine(0.35, 0.53, 0.65, 0.53, ip)
    return surf.makeImageSnapshot()


# ---------- FPS 3D Perspective Renderer (Live FPSAimEnv geometry!) ----------

def _cam_basis(yaw_deg: float, pitch_deg: float):
    yr, pr = math.radians(yaw_deg), math.radians(pitch_deg)
    cp = math.cos(pr)
    fwd = (math.sin(yr) * cp, math.sin(pr), math.cos(yr) * cp)
    right = (math.cos(yr), 0.0, -math.sin(yr))
    up = (
        fwd[1] * right[2] - fwd[2] * right[1],
        fwd[2] * right[0] - fwd[0] * right[2],
        fwd[0] * right[1] - fwd[1] * right[0],
    )
    return right, up, fwd

def _to_cam(pt, eye, right, up, fwd):
    dx, dy, dz = pt[0] - eye[0], pt[1] - eye[1], pt[2] - eye[2]
    return (
        dx * right[0] + dy * right[1] + dz * right[2],
        dx * up[0] + dy * up[1] + dz * up[2],
        dx * fwd[0] + dy * fwd[1] + dz * fwd[2],
    )

def _clip_near(pts, near=0.22):
    out = []
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        ai, bi = a[2] >= near, b[2] >= near
        if ai and bi:
            out.append(b)
        elif ai and not bi:
            t = (near - a[2]) / (b[2] - a[2] + 1e-9)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), near))
        elif not ai and bi:
            t = (near - a[2]) / (b[2] - a[2] + 1e-9)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), near))
            out.append(b)
    return out

def _proj(pt_cam, fov_deg: float):
    f = (W * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
    z = max(pt_cam[2], 0.22)
    return (W * 0.5 + pt_cam[0] / z * f, H * 0.5 - pt_cam[1] / z * f)

def render_fps_canvas(c: sk.Canvas, fps_data: dict[str, Any], px: float, pz: float,
                      yaw: float, pitch: float, fov: float, targets: list[dict],
                      hit_flash: float = 0.0, dx_lbl: float = 0.0, dy_lbl: float = 0.0,
                      kills: int = 0, step_tag: str = "", shot_beam: float = 0.0,
                      recoil: float = 0.0):
    eye = (px, 1.65, pz)
    right, up, fwd = _cam_basis(yaw, pitch + recoil)

    # Background obsidian-slate sky/floor split via horizon line
    bg_grad = sk.GradientShader.MakeLinear(
        [(0, 0), (0, H)],
        [argb((14, 16, 22)), argb((9, 10, 14))],
    )
    c.drawRect(sk.Rect.MakeWH(W, H), sk.Paint(Shader=bg_grad))

    def draw_poly3d(pts_w, fill_col, stroke_col=None, sw=1.5):
        pc = [_to_cam(p, eye, right, up, fwd) for p in pts_w]
        pc = _clip_near(pc)
        if len(pc) < 3:
            return
        pts2 = [_proj(p, fov) for p in pc]
        path = sk.Path()
        path.moveTo(*pts2[0])
        for q in pts2[1:]:
            path.lineTo(*q)
        path.close()
        if fill_col is not None:
            c.drawPath(path, sk.Paint(AntiAlias=True, Color=fill_col))
        if stroke_col is not None:
            c.drawPath(path, sk.Paint(AntiAlias=True, Color=stroke_col,
                                      Style=sk.Paint.kStroke_Style, StrokeWidth=sw))

    # Architectural floor plane & recessed perspective lines (x in [-8,8], z in [-2,34])
    draw_poly3d([(-8, 0, -2), (8, 0, -2), (8, 0, 34), (-8, 0, 34)], argb((18, 20, 26)))
    lp = sk.Paint(AntiAlias=True, Color=argb((46, 52, 64), 130), StrokeWidth=1.4)
    for x in range(-8, 9, 2):
        a = _to_cam((x, 0, -1), eye, right, up, fwd)
        b = _to_cam((x, 0, 34), eye, right, up, fwd)
        clipped = _clip_near([a, b])
        if len(clipped) == 2:
            p0, p1 = _proj(clipped[0], fov), _proj(clipped[1], fov)
            c.drawLine(p0[0], p0[1], p1[0], p1[1], lp)
    for z in range(0, 35, 3):
        a = _to_cam((-8, 0, z), eye, right, up, fwd)
        b = _to_cam((8, 0, z), eye, right, up, fwd)
        clipped = _clip_near([a, b])
        if len(clipped) == 2:
            p0, p1 = _proj(clipped[0], fov), _proj(clipped[1], fov)
            c.drawLine(p0[0], p0[1], p1[0], p1[1], lp)

    # Arena back & side walls (minimal architectural gallery feel)
    draw_poly3d([(-8, 0, 34), (8, 0, 34), (8, 5.2, 34), (-8, 5.2, 34)], argb((22, 24, 32)), argb((56, 62, 74)), 1.5)
    draw_poly3d([(-8, 0, -2), (-8, 0, 34), (-8, 5.2, 34), (-8, 5.2, -2)], argb((16, 18, 24)), argb((42, 46, 56)), 1.0)
    draw_poly3d([(8, 0, -2), (8, 0, 34), (8, 5.2, 34), (8, 5.2, -2)], argb((16, 18, 24)), argb((42, 46, 56)), 1.0)

    # Depth-sorted covers & live targets
    draw_items = []
    for cov in fps_data["covers"]:
        cx, cz = 0.5 * (cov["x0"] + cov["x1"]), 0.5 * (cov["z0"] + cov["z1"])
        d = (cx - px) ** 2 + (cz - pz) ** 2
        draw_items.append(("cover", d, cov))
    for tgt in targets:
        if not tgt["alive"]:
            continue
        d = (tgt["x"] - px) ** 2 + (tgt["z"] - pz) ** 2
        draw_items.append(("target", d, tgt))
    draw_items.sort(key=lambda x: -x[1])

    for kind, _, item in draw_items:
        if kind == "cover":
            x0, x1, y0, y1, z0, z1 = item["x0"], item["x1"], item["y0"], item["y1"], item["z0"], item["z1"]
            # Front, top, left, right faces
            draw_poly3d([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], argb((38, 43, 54)), argb((78, 86, 102)), 1.6)
            draw_poly3d([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], argb((52, 58, 72)), argb((86, 95, 112)), 1.2)
            draw_poly3d([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], argb((30, 34, 44)))
            draw_poly3d([(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)], argb((30, 34, 44)))
        else:
            tx, tz = item["x"], item["z"]
            hw = 0.28
            # Clean matte body silhouette (fades out cleanly during headshot shatter)
            body_a = int(255 * item["_dying"]) if item.get("_dying", 0.0) > 0.0 else 255
            draw_poly3d([(tx - hw, 0, tz), (tx + hw, 0, tz), (tx + hw, 1.32, tz), (tx - hw, 1.32, tz)],
                        argb((226, 224, 218), body_a), argb((120, 126, 138), body_a), 1.5)
            # Crisp glowing vermilion head sphere
            hc = _to_cam((tx, 1.56, tz), eye, right, up, fwd)
            if hc[2] > 0.3:
                hx, hy = _proj(hc, fov)
                f_len = (W * 0.5) / math.tan(math.radians(fov) * 0.5)
                hr = max(6.0, 0.24 / hc[2] * f_len)
                if item.get("_dying", 0.0) > 0.0:
                    dp = item["_dying"]
                    ring_p = sk.Paint(AntiAlias=True, Color=argb(ACCENT_RGB, int(255 * dp)),
                                      Style=sk.Paint.kStroke_Style, StrokeWidth=4.0 * dp)
                    c.drawCircle(hx, hy, hr * (1.2 + 2.6 * (1.0 - dp)), ring_p)
                    c.drawCircle(hx, hy, hr * (0.4 + 0.6 * dp), sk.Paint(AntiAlias=True, Color=argb((255, 220, 200), int(255 * dp))))
                else:
                    glow = sk.Paint(AntiAlias=True, Color=argb(ACCENT_RGB, 95))
                    glow.setMaskFilter(sk.MaskFilter.MakeBlur(sk.kNormal_BlurStyle, hr * 0.65))
                    c.drawCircle(hx, hy, hr * 1.45, glow)
                    c.drawCircle(hx, hy, hr, sk.Paint(AntiAlias=True, Color=ACCENT))
                    c.drawCircle(hx - hr * 0.26, hy - hr * 0.26, hr * 0.24, sk.Paint(AntiAlias=True, Color=argb((255, 220, 200), 190)))

    # Crisp tracer pulse on shot frame
    if shot_beam > 0.0:
        bp = sk.Paint(AntiAlias=True, Color=argb(ACCENT_RGB, int(230 * shot_beam)),
                      StrokeWidth=3.0 + 3.0 * shot_beam, StrokeCap=sk.Paint.kRound_Cap)
        c.drawLine(W * 0.5 + 140, H * 0.92, W * 0.5, H * 0.5, bp)

    # Minimal athletic precision crosshair (center)
    cx, cy = W * 0.5, H * 0.5
    gap = 9.0 + 18.0 * hit_flash
    arm = 14.0
    ch_col = ACCENT if hit_flash > 0.1 else WHITE
    cp = sk.Paint(AntiAlias=True, Color=ch_col, StrokeWidth=2.4, StrokeCap=sk.Paint.kRound_Cap)
    c.drawLine(cx - gap - arm, cy, cx - gap, cy, cp)
    c.drawLine(cx + gap, cy, cx + gap + arm, cy, cp)
    c.drawLine(cx, cy - gap - arm, cx, cy - gap, cp)
    c.drawLine(cx, cy + gap, cx, cy + gap + arm, cp)
    c.drawCircle(cx, cy, 2.5, sk.Paint(AntiAlias=True, Color=ch_col))

    # Crisp X hitmarker on headshot!
    if hit_flash > 0.01:
        hm = sk.Paint(AntiAlias=True, Color=argb(ACCENT_RGB, int(255 * hit_flash)),
                      StrokeWidth=3.2, StrokeCap=sk.Paint.kRound_Cap)
        d0, d1 = 10 + 14 * (1.0 - hit_flash), 26 + 22 * (1.0 - hit_flash)
        for sx, sy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
            c.drawLine(cx + sx * d0, cy + sy * d0, cx + sx * d1, cy + sy * d1, hm)

    # Restrained diegetic label (no cards, no borders!)
    draw_text(c, FONT_DISPLAY, "FPS Aim", 32, 92, 94, WHITE, tracking=-0.025)
    draw_text(c, FONT_MONO, f"mouse_move_rel  dx {dx_lbl:+.0f}  dy {dy_lbl:+.0f}", 18, 94, 130, MUTED_D, tracking=0.0)
    draw_text(c, FONT_MONO, f"{kills} / 3", 22, W - 92, 94, ACCENT if hit_flash > 0.1 else WHITE, align=1.0, tracking=0.0)
    if step_tag:
        draw_text(c, FONT_REG, step_tag, 18, W - 92, 128, argb(ACCENT_RGB, 240), align=1.0, tracking=0.0)


# ---------- Build FPS Beat Segments ----------

class FilmBuilder:
    def __init__(self, trace: dict[str, Any]):
        self.trace = trace
        self._build_fps_timeline()
        self._build_static_caches()
        self._build_kinetic_lines()
        self._build_fx_objects()

    def _build_fps_timeline(self):
        # Extract the 3 kill segments from real FPSAimEnv trace (frames 0..9)
        f_frames = self.trace["fps_aim"]["frames"]
        ev = self.trace["fps_aim"]["events"]
        kill_indices = [i + 1 for i, e in enumerate(ev) if e["kill"]]
        # Segment bounds: (start_f, flick_end_f, shot_f, hold_end_f, pre_state, post_state, dx, dy)
        # Matches build_audio.py headshot timestamps: 144, 216, 288!
        prev_idx = 0
        self.fps_segs = []
        shots = [144, 216, 288]
        starts = [96, 168, 240]
        ends = [168, 240, 384]
        for k, ki in enumerate(kill_indices[:3]):
            pre_s = f_frames[prev_idx]
            aim_s = f_frames[max(prev_idx, ki - 1)]
            post_s = f_frames[ki]
            dx_tot = sum(e["dx"] for e in ev[prev_idx:ki])
            dy_tot = sum(e["dy"] for e in ev[prev_idx:ki])
            self.fps_segs.append({
                "start": starts[k],
                "shot": shots[k],
                "end": ends[k],
                "pre": pre_s,
                "aim": aim_s,
                "post": post_s,
                "dx": dx_tot,
                "dy": dy_tot,
                "kills_after": k + 1,
            })
            prev_idx = ki

    def _build_kinetic_lines(self):
        self.hook_line = kt.title(FONT_DISPLAY, "One mouse. One keyboard.", size=86, frame=(W, H), tracking=-0.03)
        self.hook_phrase = kt.Phrase(self.hook_line, ["One mouse.", "One keyboard."])
        self.seven_line = kt.title(FONT_DISPLAY, "Seven worlds.", size=92, frame=(W, H), tracking=-0.03)
        self.rlvr_line = kt.title(FONT_DISPLAY, "Built for RLVR.", size=94, frame=(W, H), tracking=-0.03)
        self.rlvr_phrase = kt.Phrase(self.rlvr_line, ["Built for", "RLVR."])
        self.alt_lines = kt.alternates(
            FONT_DISPLAY,
            [
                "One harness. Real inputs.",
                "One harness. Verifiable rewards.",
                "One harness. Per-game LoRA.",
            ],
            prefix="One harness.",
            size=76,
            frame=(W, H),
            tracking=-0.028,
        )
        self.final_wordmark = kt.title(FONT_DISPLAY, "NOCA Game", size=112, frame=(W, H), center=(0.5, 0.47), tracking=-0.035)

    def _build_fx_objects(self):
        y, x = np.indices((H, W), dtype=np.float32)
        order_h = x / W + 0.055 * np.sin(y * 5.2 / H)
        self.halftone_seven = fx.Halftone(order_h, cell=14, spread=0.16)
        self.halftone_read = np.clip((0.28 - np.abs(y / H - 0.5)) / 0.11, 0.0, 1.0)
        order_f = 1.0 - (x / W) + 0.05 * np.cos(y * 4.5 / H)
        self.halftone_final = fx.Halftone(order_f, cell=14, spread=0.16)
        self.halftone_final_read = np.clip((0.30 - np.abs(y / H - 0.47)) / 0.12, 0.0, 1.0)

        # Headshot glow mask centered on reticle
        dist = np.hypot(x - W * 0.5, y - H * 0.5)
        self.center_bloom_mask = np.clip(1.0 - dist / 240.0, 0.0, 1.0) ** 2.2

        # Static solid text transition plates for "Seven worlds." and "NOCA Game"
        self.seven_dark_on_light = draw_on_surface(PAPER_RGB, lambda c: c.drawPath(self.seven_line.path, sk.Paint(AntiAlias=True, Color=INK)))
        self.seven_light_on_dark = draw_on_surface(STAGE_RGB, lambda c: c.drawPath(self.seven_line.path, sk.Paint(AntiAlias=True, Color=WHITE)))
        self.final_light_on_dark = draw_on_surface(STAGE_RGB, lambda c: c.drawPath(self.final_wordmark.path, sk.Paint(AntiAlias=True, Color=WHITE)))
        self.final_dark_on_light = draw_on_surface(PAPER_RGB, lambda c: c.drawPath(self.final_wordmark.path, sk.Paint(AntiAlias=True, Color=INK)))

    def _build_static_caches(self):
        # Warm subtle film grain (+/- 1.5 luma) so solid paper/obsidian feels tactile, zero banding
        rng = np.random.default_rng(2026)
        self.grain = rng.normal(0.0, 1.4, (H, W, 1)).astype(np.float32)

        # Precompute Connect4 board disc drop list + initial settled grid
        drops = self.trace["connect4"]["drops"]
        self.c4_pre_drops = drops[:-5]
        self.c4_final_drops = drops[-5:]

        # Precompute clean montage still plates (rendered once for Scene 8 rapid 7-world peak flashes!)
        self.montage_plates = [
            self._fps_plate_at(self.fps_segs[0], shot_progress=0.5),
            self.render_chess(480),
            self.render_tetris(926),
            self.render_2048(1135),
            self.render_minesweeper(1235),
            self.render_connect4(1358),
            self.render_sudoku(1432),
        ]

    # ---------- Scene 0: Hook ----------
    def render_hook(self, f: int) -> np.ndarray:
        def draw(c: sk.Canvas):
            for grp in self.hook_phrase.read(f, [6, 34], half=2.8, offset=(0, 20), balance=True, lead=3, move=18):
                grp.draw(c, INK, start_color=MUTED_L, blur=3.5)
            # Subtle hairline vermilion dot beneath center as cursor target
            dot_p = ease_out_expo((f - 48) / 20.0)
            cx, cy = W * 0.5, H * 0.5 + 88
            if dot_p > 0.01:
                c.drawCircle(cx, cy, 5.5 * dot_p, sk.Paint(AntiAlias=True, Color=ACCENT))
            # Cursor glides gracefully in, pulls back slightly, clicks at f96
            t_in = ease_in_out_quint((f - 18) / 58.0)
            mx = lerp(W * 0.64, cx, t_in)
            my = lerp(H * 0.72, cy, t_in) - 8.0 * math.sin(clamp((f - 76) / 14.0) * math.pi)
            draw_cursor(c, mx, my, scale=1.18, down=(f >= 92), light=True,
                        click_ring=((f - 94) / 12.0 if f >= 94 else -1.0))
        return draw_on_surface(PAPER_RGB, draw)

    # ---------- Scene 1: FPS Aim ----------
    def _fps_plate_at(self, seg: dict[str, Any], shot_progress: float = 0.0, force_f: int | None = None) -> np.ndarray:
        if force_f is not None:
            f = force_f
        else:
            f = int(lerp(seg["start"], seg["end"], shot_progress))
        t_flick = clamp((f - (seg["start"] + 4)) / max(1, seg["shot"] - seg["start"] - 6))
        ef = ease_out_expo(t_flick)
        post_shot = f >= seg["shot"]
        since_shot = max(0, f - seg["shot"])
        hit_flash = max(0.0, 1.0 - since_shot / 16.0) if post_shot else 0.0
        recoil = -2.0 * (1.0 - math.exp(-since_shot / 1.5)) * math.exp(-since_shot / 5.5) if post_shot else 0.0
        beam = max(0.0, 1.0 - since_shot / 4.0) if post_shot else 0.0

        # Use aim pose at end of flick for accurate ray alignment
        src_a = seg["pre"]
        src_b = seg["post"]
        px = lerp(src_a["px"], src_b["px"], ef)
        pz = lerp(src_a["pz"], src_b["pz"], ef)
        yaw = lerp(src_a["yaw"], src_b["yaw"], ef)
        pitch = lerp(src_a["pitch"], src_b["pitch"], ef)
        fov = lerp(src_a["fov"], src_b["fov"], ef)
        if post_shot:
            post_alive_ids = {t["tid"] for t in seg["post"]["targets"] if t["alive"]}
            targets = [t for t in seg["post"]["targets"] if t["alive"]]
            if since_shot < 10:
                for prev_t in seg["pre"]["targets"]:
                    if prev_t["alive"] and prev_t["tid"] not in post_alive_ids:
                        dt_copy = dict(prev_t)
                        dt_copy["_dying"] = 1.0 - since_shot / 10.0
                        targets.append(dt_copy)
        else:
            targets = seg["pre"]["targets"]
        # Subtle living idle sway during pre-cut bar 3 break
        if f > 304:
            sway = (f - 304) / 60.0
            yaw += 0.45 * math.sin(sway * 2.1)
            fov -= 6.0 * ease_out_cubic(clamp((f - 318) / 42.0))

        # Directional shutter motion blur during rapid flicks
        is_flicking = (seg["start"] + 5) <= f < (seg["shot"] - 1) and abs(seg["dx"]) > 8.0
        if is_flicking and force_f is not None:
            samples = 4
            acc = np.zeros((H, W, 3), dtype=np.float32)
            for s in range(samples):
                off = (s / (samples - 1) - 0.5) * 0.55
                tf_s = clamp((f + off - (seg["start"] + 4)) / max(1, seg["shot"] - seg["start"] - 6))
                efs = ease_out_expo(tf_s)
                frame = draw_on_surface(
                    STAGE_RGB,
                    lambda c, efs=efs: render_fps_canvas(
                        c, self.trace["fps_aim"],
                        lerp(src_a["px"], src_b["px"], efs),
                        lerp(src_a["pz"], src_b["pz"], efs),
                        lerp(src_a["yaw"], src_b["yaw"], efs),
                        lerp(src_a["pitch"], src_b["pitch"], efs),
                        lerp(src_a["fov"], src_b["fov"], efs),
                        targets, hit_flash=0.0,
                        dx_lbl=seg["dx"] * efs, dy_lbl=seg["dy"] * efs,
                        kills=seg["kills_after"] - 1, step_tag="",
                    ),
                )
                acc += frame
            return np.clip(acc / samples, 0, 255).astype(np.uint8)

        kills_disp = seg["kills_after"] if post_shot else seg["kills_after"] - 1
        tag = "Headshot" if (post_shot and since_shot < 22) else ""
        plate = draw_on_surface(
            STAGE_RGB,
            lambda c: render_fps_canvas(
                c, self.trace["fps_aim"], px, pz, yaw, pitch, fov, targets,
                hit_flash=hit_flash, dx_lbl=seg["dx"] * ef, dy_lbl=seg["dy"] * ef,
                kills=kills_disp, step_tag=tag, shot_beam=beam, recoil=recoil,
            ),
        )
        # Light on contact via Cinetic fx.spill on headshot frames!
        if post_shot and since_shot < 10:
            gain = 0.58 * (1.0 - since_shot / 10.0) ** 1.4
            plate = fx.spill(plate, self.center_bloom_mask, ACCENT_RGB, radius=42, gain=gain)
        return plate

    def render_fps(self, f: int) -> np.ndarray:
        seg = self.fps_segs[0]
        for s in self.fps_segs:
            if s["start"] <= f < s["end"]:
                seg = s
                break
        return self._fps_plate_at(seg, force_f=f)

    # ---------- Scene 2: Chess (Real Stockfish 18 UCI) ----------
    def render_chess(self, f: int) -> np.ndarray:
        steps = self.trace["chess"]["steps"]
        sq = 104  # 832x832 gallery board!
        bx, by = 220, 124
        bw = sq * 8

        # Determine active half-move (f396 + k*28, 10 legal plies -> ends f676)
        ply_dur = 28
        raw = (f - 396) / ply_dur
        if raw < 0:
            active_idx = 0
            local_f = -1
        elif raw >= 10:
            active_idx = 10
            local_f = 999
        else:
            active_idx = int(raw) + 1
            local_f = f - (396 + int(raw) * ply_dur)

        # Pre-move state vs post-move state
        prev_st = steps[max(0, active_idx - 1)]
        curr_st = steps[active_idx]
        is_animating = (1 <= active_idx <= 10 and 0 <= local_f < ply_dur)

        def sq_center(r: int, col: int) -> tuple[float, float]:
            return (bx + col * sq + sq * 0.5, by + r * sq + sq * 0.5)

        def draw(c: sk.Canvas):
            # Subtle warm floor shadow under the gallery board
            sh = sk.Paint(AntiAlias=True, Color=argb((20, 22, 28), 32))
            sh.setMaskFilter(sk.MaskFilter.MakeBlur(sk.kNormal_BlurStyle, 28.0))
            c.drawRect(sk.Rect.MakeLTRB(bx + 12, by + 22, bx + bw + 12, by + bw + 26), sh)

            light_sq = argb((234, 229, 216))
            dark_sq = argb((111, 133, 112))
            hl_from = argb((240, 78, 35), 70)
            hl_to = argb((240, 78, 35), 110)

            for r in range(8):
                for col in range(8):
                    rect = sk.Rect.MakeXYWH(bx + col * sq, by + r * sq, sq, sq)
                    c.drawRect(rect, sk.Paint(Color=(light_sq if (r + col) % 2 == 0 else dark_sq)))
                    if active_idx >= 1 and curr_st["from_rc"] is not None:
                        if [r, col] == curr_st["from_rc"]:
                            c.drawRect(rect, sk.Paint(Color=hl_from))
                        elif [r, col] == curr_st["to_rc"] and (not is_animating or local_f >= 16):
                            c.drawRect(rect, sk.Paint(Color=hl_to))

            # Subtle algebraic coordinates cleanly OUTSIDE board edge (zero occlusion!)
            coord_col = argb(INK_RGB, 145)
            for i, fl in enumerate("abcdefgh"):
                draw_text(c, FONT_MONO, fl, 16, bx + i * sq + sq * 0.5, by + bw + 28, coord_col, align=0.5, tracking=0.0)
            for r in range(8):
                draw_text(c, FONT_MONO, str(8 - r), 16, bx - 22, by + r * sq + sq * 0.5, coord_col, align=1.0, center_ink=True, tracking=0.0)

            # Determine board pieces to draw (never teleporting both sides!)
            moving_rc_from = curr_st["from_rc"] if is_animating else None
            moving_rc_to = curr_st["to_rc"] if is_animating else None
            move_t = clamp((local_f - 6) / 15.0) if is_animating else 1.0
            move_e = ease_in_out_quint(move_t)
            board_src = prev_st["squares"] if is_animating else curr_st["squares"]

            for idx, piece in enumerate(board_src):
                if not piece:
                    continue
                r = 7 - (idx // 8)
                col = idx % 8
                if is_animating and [r, col] == moving_rc_from:
                    continue
                # Fade captured piece smoothly as incoming piece lands
                alpha = 255
                if is_animating and [r, col] == moving_rc_to and curr_st["captured"]:
                    if move_t > 0.72:
                        alpha = int(255 * (1.0 - clamp((move_t - 0.72) / 0.28)))
                spr = chess_sprite(piece, sq)
                sp = sk.Paint(AntiAlias=True)
                sp.setAlphaf(alpha / 255.0)
                c.drawImageRect(spr, sk.Rect.MakeXYWH(bx + col * sq, by + r * sq, sq, sq),
                                sk.SamplingOptions(sk.FilterMode.kLinear), sp)

            # Draw active sliding legal piece with soft lift shadow!
            if is_animating and moving_rc_from and moving_rc_to and curr_st["piece"]:
                x0, y0 = sq_center(*moving_rc_from)
                x1, y1 = sq_center(*moving_rc_to)
                cx = lerp(x0, x1, move_e)
                cy = lerp(y0, y1, move_e)
                lift = math.sin(move_t * math.pi)
                scale = 1.0 + 0.08 * lift
                if local_f >= 21:
                    scale += 0.05 * math.exp(-(local_f - 21) / 3.0) * math.cos((local_f - 21) * 1.1)
                spr = chess_sprite(curr_st["piece"], sq)
                dw = sq * scale
                c.drawImageRect(spr, sk.Rect.MakeXYWH(cx - dw * 0.5, cy - dw * 0.5 - lift * 10.0, dw, dw),
                                sk.SamplingOptions(sk.FilterMode.kLinear))

            # Draw clean cursor click-from -> click-to
            if is_animating and moving_rc_from and moving_rc_to:
                fx0, fy0 = sq_center(*moving_rc_from)
                tx1, ty1 = sq_center(*moving_rc_to)
                if local_f < 6:
                    t_c = ease_out_cubic(local_f / 6.0)
                    mx, my = lerp(fx0 + 40, fx0, t_c), lerp(fy0 + 45, fy0, t_c)
                    draw_cursor(c, mx, my, scale=0.98, down=(local_f >= 4), light=True,
                                click_ring=((local_f - 4) / 10.0 if local_f >= 4 else -1.0))
                else:
                    mx, my = lerp(fx0, tx1, move_e), lerp(fy0, ty1, move_e)
                    draw_cursor(c, mx, my, scale=0.98, down=(local_f < 21), light=True,
                                click_ring=((local_f - 21) / 9.0 if local_f >= 21 else -1.0))

            # Pure gallery right-margin typography (NO box, NO border, NO JSON wall!)
            tx = bx + bw + 116
            draw_text(c, FONT_DISPLAY, "Chess", 62, tx, 380, INK, tracking=-0.03)
            draw_text(c, FONT_REG, "Stockfish 18 · Single-ply legal", 22, tx, 424, MUTED_L, tracking=-0.01)

            # Live algebraic move ticker with clean horizontal rule
            c.drawLine(tx, 466, tx + 380, 466, sk.Paint(Color=argb((16, 17, 22), 36), StrokeWidth=1.5))
            move_str = curr_st["san"] if active_idx > 0 else "Scotch Game"
            draw_text(c, FONT_DISPLAY, move_str, 74, tx, 558, ACCENT if (active_idx > 0 and curr_st["captured"]) else INK, tracking=-0.03)
            draw_text(c, FONT_MONO, f"ply {active_idx:02d} / 10   cp loss {curr_st['cp_loss']:.1f}", 20, tx, 608, MUTED_L, tracking=0.0)

            # Clean move history line below (Scotch Game sequence, completed moves dark, current vermilion)
            seq_x = tx
            seq_y = 678
            for k in range(1, min(active_idx + 1, 11)):
                s_lbl = steps[k]["san"]
                col_c = ACCENT if k == active_idx else argb(INK_RGB, 165)
                row_y = seq_y + ((k - 1) // 2) * 34
                col_x = seq_x + ((k - 1) % 2) * 185
                draw_text(c, FONT_MONO, s_lbl, 19, col_x, row_y, col_c, tracking=0.0)

        return draw_on_surface(PAPER_RGB, draw)

    # ---------- Scene 3: Tetris SRS ----------
    def render_tetris(self, f: int) -> np.ndarray:
        placements = self.trace["tetris"]["placements"]
        cell = 44  # 440 x 880 towering well!
        wx, wy = (W - 10 * cell) // 2, (H - 20 * cell) // 2
        piece_rgb = {
            "I": (118, 195, 226),
            "O": (235, 198, 92),
            "T": (176, 148, 228),
            "S": (106, 200, 152),
            "Z": (240, 78, 35),
            "J": (110, 142, 222),
            "L": (238, 142, 82),
        }
        # 8 placements across f768..960 (24f each)
        slot = min(len(placements) - 1, max(0, (f - 768) // 24))
        lf = max(0, f - (768 + slot * 24))
        pl = placements[slot]
        drop_t = clamp(lf / 15.0)
        landed = lf >= 16
        clear_flash = 0.0
        if landed and pl["lines_cleared"] > 0:
            clear_flash = max(0.0, 1.0 - (lf - 16) / 14.0)

        punch_y = 0.0
        if landed:
            amp = 7.0 if pl["lines_cleared"] >= 2 else 3.5
            punch_y = amp * math.exp(-(lf - 16) / 3.8) * math.cos((lf - 16) * 0.9)

        def draw_tile(c, gx, gy, rgb, alpha=255, stroke_only=False):
            rx = wx + gx * cell + 2
            ry = wy + gy * cell + 2 + punch_y
            rect = sk.Rect.MakeXYWH(rx, ry, cell - 4, cell - 4)
            if stroke_only:
                c.drawRoundRect(rect, 5, 5, sk.Paint(AntiAlias=True, Color=argb(rgb, 110),
                                                     Style=sk.Paint.kStroke_Style, StrokeWidth=1.8))
                return
            c.drawRoundRect(rect, 5, 5, sk.Paint(AntiAlias=True, Color=argb(rgb, alpha)))
            # Crisp inner bevel highlight line
            c.drawLine(rx + 6, ry + 5, rx + cell - 10, ry + 5,
                       sk.Paint(AntiAlias=True, Color=argb((255, 255, 255), int(alpha * 0.35)), StrokeWidth=2.0))

        def draw(c: sk.Canvas):
            # Subtle architectural vertical grid guides (zero heavy outer card)
            gp = sk.Paint(Color=argb((255, 255, 255), 18), StrokeWidth=1.0)
            for col in range(11):
                c.drawLine(wx + col * cell, wy + punch_y, wx + col * cell, wy + 20 * cell + punch_y, gp)
            for row in range(21):
                c.drawLine(wx, wy + row * cell + punch_y, wx + 10 * cell, wy + row * cell + punch_y, gp)
            # Crisp ground baseline
            c.drawLine(wx - 24, wy + 20 * cell + 3 + punch_y, wx + 10 * cell + 24, wy + 20 * cell + 3 + punch_y,
                       sk.Paint(Color=argb((255, 255, 255), 120), StrokeWidth=2.5))

            board = pl["post_board"] if (landed and lf >= 22) else pl["pre_board"]
            for r in range(20):
                for col in range(10):
                    p = board[r][col]
                    if p is not None:
                        draw_tile(c, col, r, piece_rgb.get(p, (200, 200, 200)))

            # Draw ghost + falling piece with vertical motion blur streak!
            rgb = piece_rgb.get(pl["piece"], ACCENT_RGB)
            if not landed:
                for gx, gy in pl["cells"]:
                    if 0 <= gy < 20:
                        draw_tile(c, gx, gy, rgb, stroke_only=True)
                fall_e = drop_t ** 2.6  # crisp gravity acceleration
                offset_y = (1.0 - fall_e) * (pl["land_y"] + 2.0)
                # Motion streak behind hard drop
                if drop_t > 0.35:
                    for gx, gy in pl["cells"]:
                        top_y = max(wy, wy + (gy - offset_y - 3.0) * cell)
                        bot_y = wy + (gy - offset_y + 0.5) * cell
                        sh = sk.GradientShader.MakeLinear(
                            [(0, top_y), (0, bot_y)],
                            [argb(rgb, 0), argb(rgb, 90)],
                        )
                        c.drawRect(sk.Rect.MakeLTRB(wx + gx * cell + 4, top_y, wx + (gx + 1) * cell - 4, bot_y),
                                   sk.Paint(Shader=sh))
                for gx, gy in pl["cells"]:
                    fy = gy - offset_y
                    if fy >= -1:
                        draw_tile(c, gx, fy, rgb)
            elif lf < 22:
                for gx, gy in pl["cells"]:
                    if 0 <= gy < 20:
                        draw_tile(c, gx, gy, rgb)

            # Horizontal vermilion flash bar on real cleared rows!
            if clear_flash > 0.01:
                for r in pl["cleared_rows"]:
                    ry = wy + r * cell + punch_y
                    c.drawRect(sk.Rect.MakeXYWH(wx - 12, ry, 10 * cell + 24, cell),
                               sk.Paint(Color=argb((255, 250, 240), int(235 * clear_flash))))
                    c.drawRect(sk.Rect.MakeXYWH(wx - 32, ry + cell * 0.35, 10 * cell + 64, cell * 0.3),
                               sk.Paint(Color=argb(ACCENT_RGB, int(255 * clear_flash))))

            # Clean editorial margins
            draw_text(c, FONT_DISPLAY, "Tetris SRS", 52, 118, 490, WHITE, tracking=-0.03)
            draw_text(c, FONT_REG, "7-bag · Wall kicks · Hard drop", 20, 120, 534, MUTED_D)

            lines_now = pl["total_lines"] if landed else max(0, pl["total_lines"] - pl["lines_cleared"])
            draw_text(c, FONT_DISPLAY, f"{lines_now}", 96, W - 122, 505,
                      ACCENT if clear_flash > 0.1 else WHITE, align=1.0, tracking=-0.03)
            draw_text(c, FONT_MONO, "lines cleared", 18, W - 122, 542, MUTED_D, align=1.0, tracking=0.0)
            if pl["lines_cleared"] >= 2 and landed:
                draw_text(c, FONT_MED, "Double clear", 26, W - 122, 594, ACCENT, align=1.0, tracking=-0.02)

        plate = draw_on_surface(STAGE_RGB, draw)
        if clear_flash > 0.05:
            y, x = np.indices((H, W), dtype=np.float32)
            cy_clear = wy + np.mean(pl["cleared_rows"]) * cell + cell * 0.5
            mask = np.clip(1.0 - np.abs(y - cy_clear) / 140.0, 0.0, 1.0) ** 2.0
            plate = fx.spill(plate, mask, ACCENT_RGB, radius=36, gain=0.45 * clear_flash)
        return plate

    # ---------- Scene 4: 2048 ----------
    def render_2048(self, f: int) -> np.ndarray:
        steps = self.trace["g2048"]["steps"]
        tile_style = {
            2: ((235, 230, 218), INK),
            4: ((226, 213, 188), INK),
            8: ((238, 178, 134), INK),
            16: ((240, 134, 82), WHITE),
            32: ((236, 98, 52), WHITE),
            64: (ACCENT_RGB, WHITE),
            128: ((22, 24, 30), WHITE),
        }
        slot = min(len(steps) - 1, max(1, (f - 984) // 24 + 1))
        lf = max(0, f - (984 + (slot - 1) * 24))
        cur = steps[slot]
        prev = steps[slot - 1]
        d = cur["dir"] or "left"
        bump_map = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
        bdx, bdy = bump_map.get(d, (0, 0))
        bump = math.sin(clamp(lf / 10.0) * math.pi) * 16.0
        pop = 1.0 + 0.12 * math.exp(-max(0, lf - 4) / 4.5) * math.cos(max(0, lf - 4) * 0.9) if cur["gain"] > 0 else 1.0

        cell = 166
        gap = 18
        gs = 4 * cell + 3 * gap
        gx0 = (W - gs) // 2
        gy0 = (H - gs) // 2

        def draw(c: sk.Canvas):
            c.save()
            c.translate(bdx * bump * 0.35, bdy * bump * 0.35)
            # Minimal subtle grid slots (no heavy container chrome)
            for r in range(4):
                for col in range(4):
                    rx = gx0 + col * (cell + gap)
                    ry = gy0 + r * (cell + gap)
                    c.drawRoundRect(sk.Rect.MakeXYWH(rx, ry, cell, cell), 18, 18,
                                    sk.Paint(AntiAlias=True, Color=argb((226, 222, 212))))
            grid = cur["grid"] if lf >= 4 else prev["grid"]
            for r in range(4):
                for col in range(4):
                    v = grid[r][col]
                    if v == 0:
                        continue
                    bg, fg = tile_style.get(v, (INK_RGB, WHITE))
                    rx = gx0 + col * (cell + gap)
                    ry = gy0 + r * (cell + gap)
                    sc = pop if (v == cur["max_tile"] and cur["gain"] > 0 and lf >= 4) else 1.0
                    c.save()
                    c.translate(rx + cell * 0.5, ry + cell * 0.5)
                    c.scale(sc, sc)
                    c.drawRoundRect(sk.Rect.MakeXYWH(-cell * 0.5, -cell * 0.5, cell, cell), 18, 18,
                                    sk.Paint(AntiAlias=True, Color=argb(bg)))
                    fsize = 64 if v < 100 else 52
                    draw_text(c, FONT_DISPLAY, str(v), fsize, 0, 0, fg, align=0.5, center_ink=True, tracking=-0.03)
                    c.restore()
            c.restore()

            draw_text(c, FONT_DISPLAY, "2048", 68, 128, 495, INK, tracking=-0.03)
            draw_text(c, FONT_REG, "Expectimax oracle", 20, 130, 538, MUTED_L)
            draw_text(c, FONT_DISPLAY, f"{cur['score']}", 88, W - 128, 502, ACCENT if cur["gain"] >= 40 else INK, align=1.0, tracking=-0.03)
            draw_text(c, FONT_MONO, f"move {d.upper()}   +{cur['gain']}", 18, W - 128, 540, MUTED_L, align=1.0, tracking=0.0)

        return draw_on_surface(PAPER_RGB, draw)

    # ---------- Scene 5: Minesweeper (BFS Flood-Fill Wave!) ----------
    def render_minesweeper(self, f: int) -> np.ndarray:
        ms = self.trace["minesweeper"]
        rows, cols = ms["rows"], ms["cols"]
        cell = 76
        gap = 8
        gw = cols * cell + (cols - 1) * gap
        gx0, gy0 = (W - gw) // 2, (H - gw) // 2
        cr, cc = ms["click"]
        click_x = gx0 + cc * (cell + gap) + cell * 0.5
        click_y = gy0 + cr * (cell + gap) + cell * 0.5

        clue_rgb = {
            1: (118, 195, 226),
            2: (112, 206, 152),
            3: (240, 78, 35),
            4: (186, 152, 232),
            5: (245, 168, 82),
        }

        def draw(c: sk.Canvas):
            clicked = f >= 1176
            wave_t = max(0.0, (f - 1176) / 11.0)  # expands ~1 BFS ring every 11 frames!
            for r in range(rows):
                for col in range(cols):
                    info = ms["cells"][r][col]
                    rx = gx0 + col * (cell + gap)
                    ry = gy0 + r * (cell + gap)
                    d_ring = info["wave"]
                    rev = clicked and d_ring >= 0 and wave_t >= d_ring
                    if rev:
                        age = clamp((wave_t - d_ring) * 1.4)
                        sc = 0.86 + 0.14 * spring_overshoot(age, freq=12.0, damp=8.0)
                        c.save()
                        c.translate(rx + cell * 0.5, ry + cell * 0.5)
                        c.scale(sc, sc)
                        c.drawRoundRect(sk.Rect.MakeXYWH(-cell * 0.5, -cell * 0.5, cell, cell), 10, 10,
                                        sk.Paint(AntiAlias=True, Color=argb((24, 27, 36))))
                        if age < 0.45:
                            c.drawRoundRect(sk.Rect.MakeXYWH(-cell * 0.5, -cell * 0.5, cell, cell), 10, 10,
                                            sk.Paint(AntiAlias=True, Color=argb(ACCENT_RGB, int(200 * (1.0 - age / 0.45))),
                                                     Style=sk.Paint.kStroke_Style, StrokeWidth=2.5))
                        if info["clue"] > 0:
                            ccol = clue_rgb.get(info["clue"], (220, 224, 230))
                            draw_text(c, FONT_DISPLAY, str(info["clue"]), 34, 0, 0, argb(ccol), align=0.5, center_ink=True, tracking=0.0)
                        c.restore()
                    else:
                        c.drawRoundRect(sk.Rect.MakeXYWH(rx, ry, cell, cell), 10, 10,
                                        sk.Paint(AntiAlias=True, Color=argb((54, 60, 74))))
                        # Subtle top bevel
                        c.drawLine(rx + 10, ry + 6, rx + cell - 10, ry + 6,
                                   sk.Paint(Color=argb((255, 255, 255), 32), StrokeWidth=2.0))

            # Cursor glides to (4, 4) and clicks at f1176
            if f < 1196:
                t_c = ease_out_cubic(clamp((f - 1152) / 22.0))
                mx, my = lerp(click_x + 180, click_x, t_c), lerp(click_y + 140, click_y, t_c)
                draw_cursor(c, mx, my, scale=1.08, down=(1174 <= f <= 1180), light=False,
                            click_ring=((f - 1176) / 14.0 if f >= 1176 else -1.0))

            rev_cnt = sum(
                1 for r in range(rows) for col in range(cols)
                if clicked and 0 <= ms["cells"][r][col]["wave"] <= wave_t
            )
            draw_text(c, FONT_DISPLAY, "Minesweeper", 48, 104, 495, WHITE, tracking=-0.03)
            draw_text(c, FONT_REG, "Constraint solver · Flood-fill", 20, 106, 536, MUTED_D)
            draw_text(c, FONT_DISPLAY, f"{rev_cnt}", 88, W - 112, 502, ACCENT if rev_cnt > 20 else WHITE, align=1.0, tracking=-0.03)
            draw_text(c, FONT_MONO, "cells opened", 18, W - 112, 540, MUTED_D, align=1.0, tracking=0.0)

        return draw_on_surface(STAGE_RGB, draw)

    # ---------- Scene 6: Connect 4 ----------
    def render_connect4(self, f: int) -> np.ndarray:
        cell = 104
        gw, gh = 7 * cell + 44, 6 * cell + 44
        gx0, gy0 = (W - gw) // 2, (H - gh) // 2 + 12
        win_set = {tuple(x) for x in self.trace["connect4"]["win_line"]}
        won = f >= 1348

        def draw(c: sk.Canvas):
            # Clean slate architectural board with soft shadow
            sh = sk.Paint(AntiAlias=True, Color=argb((16, 17, 22), 36))
            sh.setMaskFilter(sk.MaskFilter.MakeBlur(sk.kNormal_BlurStyle, 28.0))
            c.drawRoundRect(sk.Rect.MakeXYWH(gx0 + 10, gy0 + 18, gw, gh), 28, 28, sh)
            c.drawRoundRect(sk.Rect.MakeXYWH(gx0, gy0, gw, gh), 28, 28, sk.Paint(AntiAlias=True, Color=argb((24, 30, 44))))

            def disc_xy(r, col):
                return (gx0 + 22 + col * cell + cell * 0.5, gy0 + 22 + r * cell + cell * 0.5)

            # Empty holes first
            for r in range(6):
                for col in range(7):
                    cx, cy = disc_xy(r, col)
                    c.drawCircle(cx, cy, cell * 0.39, sk.Paint(AntiAlias=True, Color=PAPER))

            # Staggered fast pre-board cascade (f1272..1294)
            for idx, d in enumerate(self.c4_pre_drops):
                start_d = 1272 + (idx / len(self.c4_pre_drops)) * 16.0
                if f < start_d:
                    continue
                t = clamp((f - start_d) / 8.0)
                tx, ty = disc_xy(d["r"], d["c"])
                yy = lerp(gy0 - 60, ty, t * t)
                col_rgb = ACCENT_RGB if d["p"] == 1 else (238, 198, 86)
                c.drawCircle(tx, yy, cell * 0.39, sk.Paint(AntiAlias=True, Color=argb(col_rgb)))

            # Final 5 dramatic gravity drops with subtle bounce settle!
            drop_frames = [1292, 1304, 1316, 1328, 1340]
            for d, sf in zip(self.c4_final_drops, drop_frames):
                if f < sf:
                    continue
                t = clamp((f - sf) / 8.0)
                tx, ty = disc_xy(d["r"], d["c"])
                # Gravity + slight rebound
                if t < 1.0:
                    yy = lerp(gy0 - 120, ty, t * t)
                else:
                    dt = (f - (sf + 8)) / 6.0
                    yy = ty - (12.0 * math.exp(-dt * 4.0) * abs(math.sin(dt * math.pi * 1.4)) if dt < 1.5 else 0.0)
                col_rgb = ACCENT_RGB if d["p"] == 1 else (238, 198, 86)
                c.drawCircle(tx, yy, cell * 0.39, sk.Paint(AntiAlias=True, Color=argb(col_rgb)))

            # Highlight winning diagonal 4-in-a-row!
            if won:
                p_w = ease_out_expo(clamp((f - 1348) / 14.0))
                pts = [disc_xy(r, col) for r, col in self.trace["connect4"]["win_line"]]
                c.drawLine(pts[0][0], pts[0][1],
                           lerp(pts[0][0], pts[-1][0], p_w), lerp(pts[0][1], pts[-1][1], p_w),
                           sk.Paint(AntiAlias=True, Color=WHITE, StrokeWidth=8.0, StrokeCap=sk.Paint.kRound_Cap))
                for r, col in win_set:
                    cx, cy = disc_xy(r, col)
                    c.drawCircle(cx, cy, cell * 0.42, sk.Paint(AntiAlias=True, Color=WHITE,
                                                               Style=sk.Paint.kStroke_Style, StrokeWidth=5.0))

            draw_text(c, FONT_DISPLAY, "Connect 4", 54, 114, 498, INK, tracking=-0.03)
            draw_text(c, FONT_REG, "Alpha-beta minimax", 20, 116, 540, MUTED_L)
            if won:
                draw_text(c, FONT_DISPLAY, "Win", 76, W - 126, 502, ACCENT, align=1.0, tracking=-0.03)
                draw_text(c, FONT_MONO, "4 in a row", 18, W - 126, 540, MUTED_L, align=1.0, tracking=0.0)

        return draw_on_surface(PAPER_RGB, draw)

    # ---------- Scene 7: Sudoku ----------
    def render_sudoku(self, f: int) -> np.ndarray:
        su = self.trace["sudoku"]
        cell = 84
        gs = 9 * cell
        gx0, gy0 = (W - gs) // 2, (H - gs) // 2
        fills = su["fills"]
        shown_n = int(clamp((f - 1368) / 56.0) * len(fills))

        def draw(c: sk.Canvas):
            thin = sk.Paint(Color=argb(INK_RGB, 42), StrokeWidth=1.5)
            thick = sk.Paint(Color=argb(INK_RGB, 210), StrokeWidth=3.2)
            for i in range(10):
                p = thick if i % 3 == 0 else thin
                c.drawLine(gx0 + i * cell, gy0, gx0 + i * cell, gy0 + gs, p)
                c.drawLine(gx0, gy0 + i * cell, gx0 + gs, gy0 + i * cell, p)
            # Givens (givens is a 0/1 mask; actual digit lives in solution!)
            for idx, is_given in enumerate(su["givens"]):
                if not is_given:
                    continue
                v = su["solution"][idx]
                r, col = idx // 9, idx % 9
                draw_text(c, FONT_MED, str(v), 42, gx0 + col * cell + cell * 0.5, gy0 + r * cell + cell * 0.5,
                          INK, align=0.5, center_ink=True, tracking=0.0)
            # Solved wave in vermilion!
            for idx, item in enumerate(fills[:shown_n]):
                age = clamp(((f - 1368) / 56.0 * len(fills) - idx) / 2.2)
                sc = 0.72 + 0.28 * ease_out_cubic(age)
                cx = gx0 + item["c"] * cell + cell * 0.5
                cy = gy0 + item["r"] * cell + cell * 0.5
                c.save()
                c.translate(cx, cy)
                c.scale(sc, sc)
                draw_text(c, FONT_DISPLAY, str(item["v"]), 44, 0, 0, ACCENT, align=0.5, center_ink=True, tracking=0.0)
                c.restore()

            draw_text(c, FONT_DISPLAY, "Sudoku", 56, 118, 498, INK, tracking=-0.03)
            draw_text(c, FONT_REG, "Exact constraint solve", 20, 120, 540, MUTED_L)
            draw_text(c, FONT_DISPLAY, f"{44 + shown_n}", 82, W - 126, 502, ACCENT if shown_n == len(fills) else INK, align=1.0, tracking=-0.03)
            draw_text(c, FONT_MONO, "/ 81 cells", 18, W - 126, 540, MUTED_L, align=1.0, tracking=0.0)

        return draw_on_surface(PAPER_RGB, draw)

    # ---------- Scene 8b: Dramatic Silence Breath ----------
    def render_rlvr(self, f: int) -> np.ndarray:
        lf = f - 1488
        def draw(c: sk.Canvas):
            for grp in self.rlvr_phrase.read(lf, [0, 12], half=2.2, offset=(0, 14), balance=True, lead=2, move=12):
                grp.draw(c, INK, start_color=MUTED_L, blur=2.5)
        return draw_on_surface(PAPER_RGB, draw)

    # ---------- Scene 9: Kinetic Alternates ----------
    def render_alternates(self, f: int) -> np.ndarray:
        slot = min(2, max(0, (f - 1536) // 32))
        lf = f - (1536 + slot * 32)
        run = self.alt_lines[slot]
        prefix_ink = run.select("One harness.")
        suffixes = ["Real inputs.", "Verifiable rewards.", "Per-game LoRA."]
        suf_ink = run.select(suffixes[slot])

        def draw(c: sk.Canvas):
            p_pref = sk.Paint(AntiAlias=True, Color=WHITE)
            c.drawPath(prefix_ink.path, p_pref)
            # Smooth local focus entrance on changing right clause only!
            u = ease_out_expo(clamp(lf / 11.0))
            dy = (1.0 - u) * 18.0
            p_suf = sk.Paint(AntiAlias=True, Color=argb(WHITE_RGB, int(255 * clamp(lf / 5.0))))
            if (1.0 - u) > 0.08:
                p_suf.setMaskFilter(sk.MaskFilter.MakeBlur(sk.kNormal_BlurStyle, 3.2 * (1.0 - u)))
            c.save()
            c.translate(0, dy)
            c.drawPath(suf_ink.path, p_suf)
            c.restore()
            # Minimal vermilion baseline indicator under active right phrase
            l, _, r, b = suf_ink.ink
            w_line = (r - l) * u
            c.drawLine(l, run.baseline + 20, l + w_line, run.baseline + 20,
                       sk.Paint(AntiAlias=True, Color=ACCENT, StrokeWidth=4.0, StrokeCap=sk.Paint.kRound_Cap))
            # Quiet CS2 replay line below (honest catalog note, subtle)
            draw_text(c, FONT_MONO, "+ CS2 X-EGO-CS replay adapter · 64 Hz raw mouse · 25 keys", 17, W * 0.5, H * 0.5 + 116,
                      argb(SLATE_DARK, 200), align=0.5, tracking=0.0)
        return draw_on_surface(STAGE_RGB, draw)

    # ---------- Scene 10: Final Lock & Still Hold ----------
    def render_final(self, f: int) -> np.ndarray:
        lf = f - 1656
        # Still 100% locked after f1728 (1.40 s clean hold!)
        dot_t = 1.0 if f >= 1728 else clamp(lf / 26.0)
        dot_s = spring_overshoot(dot_t, freq=10.0, damp=6.8)

        def draw(c: sk.Canvas):
            c.drawPath(self.final_wordmark.path, sk.Paint(AntiAlias=True, Color=INK))
            l, t, r, b = self.final_wordmark.ink
            # Single vermilion geometric reticle dot settles upper-right
            if dot_t > 0.01:
                c.drawCircle(r + 22, t + 14, 9.5 * max(0.0, dot_s), sk.Paint(AntiAlias=True, Color=ACCENT))
            # Quiet honest caption line (phone-readable, zero boxes)
            cap_a = 255 if f >= 1728 else int(255 * ease_out_cubic(clamp((lf - 10) / 20.0)))
            if cap_a > 2:
                draw_text(c, FONT_REG, "Oracle & harness demo · Built on google/gemma-4-E2B-it · Training runs on Colab",
                          22, W * 0.5, b + 58, argb(SLATE_LIGHT, cap_a), align=0.5, tracking=-0.01)
                draw_text(c, FONT_MONO, "github.com/Leonxlnx/cinetic · Stockfish 18 UCI · Dr. GRPO + BS-D-1.2-Flash",
                          17, W * 0.5, b + 96, argb(INK_RGB, int(cap_a * 0.68)), align=0.5, tracking=0.0)
        return draw_on_surface(PAPER_RGB, draw)

    # ---------- Frame Router with Cinetic Studio Transitions ----------
    def frame(self, f: int) -> np.ndarray:
        if f < 96:
            img = self.render_hook(f)
        elif f < 118:
            # Signature Cinetic fx.split seam opens out of the clicked baseline straight into FPS Aim!
            a = self.render_hook(95)
            b = self.render_fps(f)
            t = ease_in_out_quint((f - 96) / 22.0)
            img = fx.split(a, b, t, pivot=0.50, axis="x", bend=0.22, roll=0.15)
        elif f < 366:
            img = self.render_fps(f)
        elif f < 384:
            # Signature Cinetic fx.coarse_cut pixel collapse centered on crosshair -> Chess d4!
            a = self.render_fps(365)
            b = self.render_chess(384)
            img = fx.coarse_cut(a, b, (f - 366) / 18.0, origin=(W * 0.5, H * 0.5), cell=48, peak=0.44)
        elif f < 696:
            img = self.render_chess(f)
        elif f < 768:
            # Dramatic rest bar 7: Cinetic fx.Halftone dot sweep protecting "Seven worlds."
            if f < 712:
                a = self.render_chess(695)
                b = self.seven_dark_on_light
                t = ease_out_cubic((f - 696) / 16.0)
                img = cv.addWeighted(a, 1.0 - t, b, t, 0)
            elif f < 752:
                t = (f - 712) / 40.0
                cov = self.halftone_seven.at(t, protect=self.halftone_read)
                img = fx.matte(self.seven_dark_on_light, self.seven_light_on_dark, cov)
            else:
                # Cross cleanly into Tetris well
                t = ease_out_cubic((f - 752) / 16.0)
                img = cv.addWeighted(self.seven_light_on_dark, 1.0 - t, self.render_tetris(768), t, 0)
        elif f < 960:
            img = self.render_tetris(f)
        elif f < 984:
            # Signature Cinetic fx.bands horizontal slice wipe w/ motion blur -> 2048!
            a = self.render_tetris(959)
            b = self.render_2048(984)
            t = (f - 960) / 24.0
            img = fx.bands(a, b, t, cuts=[216, 432, 648, 864], order=[0.4, 0.0, 0.25, 0.65, 1.0],
                           lag=0.40, blur=28, direction=-1)
        elif f < 1152:
            img = self.render_2048(f)
        elif f < 1272:
            img = self.render_minesweeper(f)
        elif f < 1368:
            img = self.render_connect4(f)
        elif f < 1440:
            img = self.render_sudoku(f)
        elif f < 1488:
            # Bar 15 peak energy: 7 crisp rapid hard cuts across all real environments!
            idx = min(6, (f - 1440) // 7)
            img = self.montage_plates[idx]
        elif f < 1536:
            # Bar 15 silence break: "Built for RLVR."
            img = self.render_rlvr(f)
        elif f < 1632:
            img = self.render_alternates(f)
        elif f < 1656:
            # Final Cinetic fx.Halftone protecting "NOCA Game" wordmark!
            t = (f - 1632) / 24.0
            cov = self.halftone_final.at(t, protect=self.halftone_final_read)
            img = fx.matte(self.final_light_on_dark, self.final_dark_on_light, cov)
        else:
            img = self.render_final(f)

        # Apply subtle analog grain ONLY before the final clean still hold (keep final frame razor-sharp!)
        if f < 1728:
            out = np.clip(img.astype(np.float32) + self.grain, 0, 255).astype(np.uint8)
            return out
        return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proof", action="store_true", help="Render key proof frames to /tmp/cinetic-noca/proofs/")
    ap.add_argument("--encode", action="store_true", help="Render full 1080p60 MP4 + mux mix.wav")
    args = ap.parse_args()

    trace = json.loads(TRACE_PATH.read_text())
    fb = FilmBuilder(trace)

    if args.proof:
        PROOF_DIR.mkdir(parents=True, exist_ok=True)
        picks = [
            (60, "01_hook_paper"),
            (105, "02_split_seam_tx"),
            (144, "03_fps_headshot"),
            (204, "04_fps_flick_blur"),
            (374, "05_coarse_cut_tx"),
            (464, "06_chess_mid_move"),
            (578, "07_chess_capture"),
            (732, "08_halftone_seven"),
            (952, "09_tetris_double_clear"),
            (970, "10_bands_tx"),
            (1136, "11_2048_64_merge"),
            (1208, "12_minesweeper_wave"),
            (1356, "13_connect4_win"),
            (1420, "14_sudoku_wave"),
            (1512, "15_built_for_rlvr"),
            (1582, "16_one_harness_alt"),
            (1644, "17_halftone_final_tx"),
            (1760, "18_final_lock"),
        ]
        t0 = time.time()
        for f, name in picks:
            rgb = fb.frame(f)
            cv.imwrite(str(PROOF_DIR / f"{name}.png"), cv.cvtColor(rgb, cv.COLOR_RGB2BGR))
        print(f"WROTE {len(picks)} proofs to {PROOF_DIR} in {time.time() - t0:.2f}s")
        return

    if args.encode:
        assert MIX_WAV.exists(), f"Missing {MIX_WAV}; run build_audio.py first."
        OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
        tmp_mp4 = Path("/tmp/cinetic-noca/noca_game_cinetic_tmp.mp4")
        cmd = [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
            "-i", "pipe:0",
            "-i", str(MIX_WAV),
            "-c:v", "libx264", "-preset", "medium", "-crf", "17",
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-af", "aresample=192000,alimiter=limit=0.68:attack=2:release=40:level=disabled,aresample=48000",
            "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
            "-movflags", "+faststart",
            "-shortest",
            str(tmp_mp4),
        ]
        t0 = time.time()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        for f in range(TOTAL_FRAMES):
            rgb = fb.frame(f)
            proc.stdin.write(rgb.tobytes())
            if (f + 1) % 300 == 0 or f == TOTAL_FRAMES - 1:
                dt = time.time() - t0
                print(f"  frame {f + 1}/{TOTAL_FRAMES} ({(f + 1) / TOTAL_FRAMES * 100:.0f}%) elapsed={dt:.1f}s ({(f + 1) / dt:.1f} fps)", flush=True)
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with rc={rc}")
        tmp_mp4.replace(OUT_MP4)
        print(f"FINISHED {OUT_MP4} ({OUT_MP4.stat().st_size / 1024 / 1024:.2f} MiB) in {time.time() - t0:.1f}s")
        return

    ap.print_help()


if __name__ == "__main__":
    main()
