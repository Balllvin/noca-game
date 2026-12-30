#!/usr/bin/env python3
"""Build beat-locked 48 kHz stereo soundtrack + CC0 BigSoundBank foley for NOCA Game.

Uses:
  - Music: "Cipher" by Kevin MacLeod (incompetech.com), CC BY 4.0, 150.00 BPM exact.
  - Foley: BigSoundBank recordings by Joseph Sardin (CC0 1.0):
      s1742 Apple Magic Mouse click
      s2842 Typewriter key strike
      s1800 / s1801 Short & medium air pass
      s1011 Clapperboard snap (trimmed transient for headshot / hard-drop accents)

All sound attacks are placed at exact 60 fps frame timestamps exported by the timeline.
Outputs /tmp/cinetic-noca/mix.wav normalized to ~ -14.5 LUFS, TP <= -1.2 dBTP.
"""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from scipy import signal

AUDIO_DIR = Path("/tmp/cinetic-audio")
OUT_DIR = Path("/tmp/cinetic-noca")
OUT_RAW = OUT_DIR / "mix_raw.wav"
OUT_WAV = OUT_DIR / "mix.wav"
SR = 48000
FPS = 60
TOTAL_FRAMES = 1812  # 30.20 s
TOTAL_SAMPLES = round(TOTAL_FRAMES / FPS * SR)

# Source start inside Cipher2.mp3 locked to bar 0 beat 0 (verified 150.00 BPM, phase=12.015s).
CIPHER_START_S = 12.015


def decode_stereo_48k(path: Path, start: float = 0.0, duration: float | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.6f}", "-i", str(path)]
    if duration is not None:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += ["-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, "<f4").reshape(-1, 2).copy()


def write_wav_f32_to_s16(path: Path, audio: np.ndarray) -> None:
    clipped = np.clip(audio, -0.999, 0.999)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def trim_to_peak(x: np.ndarray, pre_ms: float = 4.0, max_ms: float = 220.0) -> np.ndarray:
    mono = np.abs(x).max(axis=1)
    pk = int(np.argmax(mono))
    start = max(0, pk - round(pre_ms * SR / 1000))
    end = min(len(x), start + round(max_ms * SR / 1000))
    out = x[start:end].copy()
    # Gentle fade-out on last 18 ms so trims never click
    fade = min(len(out), round(0.018 * SR))
    if fade > 0:
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
    peak = float(np.abs(out).max())
    if peak > 1e-6:
        out /= peak
    return out


def pan_gains(pan: float) -> tuple[float, float]:
    # Constant-power pan in [-1, 1]
    theta = (np.clip(pan, -1.0, 1.0) + 1.0) * (np.pi / 4.0)
    return float(np.cos(theta)), float(np.sin(theta))


def place(bus: np.ndarray, clip: np.ndarray, frame: float, gain: float = 1.0, pan: float = 0.0) -> None:
    idx = round(frame / FPS * SR)
    if idx >= len(bus) or idx + len(clip) <= 0:
        return
    l_g, r_g = pan_gains(pan)
    c0 = max(0, -idx)
    b0 = max(0, idx)
    n = min(len(bus) - b0, len(clip) - c0)
    mono = 0.5 * (clip[c0:c0 + n, 0] + clip[c0:c0 + n, 1]) if clip.shape[1] == 2 else clip[c0:c0 + n, 0]
    bus[b0:b0 + n, 0] += mono * (gain * l_g)
    bus[b0:b0 + n, 1] += mono * (gain * r_g)


def synth_sub_thud(freq_hi: float = 140.0, freq_lo: float = 48.0, dur_s: float = 0.19) -> np.ndarray:
    n = round(dur_s * SR)
    t = np.arange(n, dtype=np.float32) / SR
    f = freq_lo + (freq_hi - freq_lo) * np.exp(-t * 28.0)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    env = np.exp(-t * 15.0) * (1.0 - np.exp(-t * 450.0))
    s = np.sin(phase) * env
    return np.stack([s, s], axis=1).astype(np.float32)


def synth_headshot_ping() -> np.ndarray:
    n = round(0.16 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    # Crisp metallic double-harmonic ping (clean, tactile, not shrill)
    env = np.exp(-t * 34.0) * (1.0 - np.exp(-t * 900.0))
    s = (0.65 * np.sin(2 * np.pi * 1760 * t) + 0.35 * np.sin(2 * np.pi * 2640 * t)) * env
    return np.stack([s, s], axis=1).astype(np.float32)


def synth_soft_pop(freq: float = 520.0, dur_s: float = 0.085) -> np.ndarray:
    n = round(dur_s * SR)
    t = np.arange(n, dtype=np.float32) / SR
    f = freq * (1.0 + 0.35 * np.exp(-t * 60.0))
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    env = np.exp(-t * 48.0) * (1.0 - np.exp(-t * 700.0))
    s = np.sin(phase) * env
    return np.stack([s, s], axis=1).astype(np.float32)


def build_music_bed() -> np.ndarray:
    cipher = AUDIO_DIR / "cipher.mp3"
    # Take 27.20 s of Cipher from bar 0 (12.015s -> 39.215s, right to bar 17 downbeat),
    # then crossfade smoothly into Cipher's natural ending chord decay (218.5..223.0s).
    main = decode_stereo_48k(cipher, start=CIPHER_START_S, duration=27.60)
    tail = decode_stereo_48k(cipher, start=219.60, duration=4.20)
    bus = np.zeros((TOTAL_SAMPLES, 2), dtype=np.float32)

    # Fade in over 40 ms so start is click-free
    fi = round(0.04 * SR)
    main[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]

    # Put main into bus up to frame 1632 (27.20s) + 0.35s crossfade overlap
    end_main = round(27.20 * SR)
    xfade = round(0.40 * SR)
    n_main = min(len(main), end_main + xfade, TOTAL_SAMPLES)
    bus[:n_main] += main[:n_main]

    # Crossfade real Cipher ending tail into last 3.00 s (27.20..30.20s)
    tail_len = min(len(tail), TOTAL_SAMPLES - end_main)
    if tail_len > 0:
        # Cosine crossfade out of main tail, into Cipher decay tail
        cf = min(xfade, tail_len)
        w_out = np.cos(np.linspace(0, np.pi / 2, cf, dtype=np.float32))[:, None]
        w_in = np.sin(np.linspace(0, np.pi / 2, cf, dtype=np.float32))[:, None]
        bus[end_main:end_main + cf] = bus[end_main:end_main + cf] * w_out + tail[:cf] * w_in
        if tail_len > cf:
            bus[end_main + cf:end_main + tail_len] = tail[cf:tail_len]

    # Carve a subtle clean silence dip at the dramatic RLVR pause: bar 15 beats 2..3 (24.80..25.55s)
    d0, d1 = round(24.78 * SR), round(25.56 * SR)
    dip = np.ones(TOTAL_SAMPLES, dtype=np.float32)
    r = round(0.05 * SR)
    dip[d0:d0 + r] = np.linspace(1.0, 0.14, r, dtype=np.float32)
    dip[d0 + r:d1 - r] = 0.14
    dip[d1 - r:d1] = np.linspace(0.14, 1.0, r, dtype=np.float32)
    bus *= dip[:, None]

    # Clean final 0.55 s fade to silence
    fo = round(0.55 * SR)
    bus[-fo:] *= np.cos(np.linspace(0.0, np.pi / 2.0, fo, dtype=np.float32))[:, None]
    # Gentle bass headroom
    sos = signal.butter(2, 32.0, btype="highpass", fs=SR, output="sos")
    bus = signal.sosfilt(sos, bus, axis=0).astype(np.float32)
    return bus


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    music = build_music_bed() * 0.86
    sfx = np.zeros((TOTAL_SAMPLES, 2), dtype=np.float32)

    mouse = trim_to_peak(decode_stereo_48k(AUDIO_DIR / "bsb_mouse.mp3"), pre_ms=3, max_ms=110)
    key = trim_to_peak(decode_stereo_48k(AUDIO_DIR / "bsb_key.mp3"), pre_ms=3, max_ms=120)
    whoosh_s = trim_to_peak(decode_stereo_48k(AUDIO_DIR / "bsb_whoosh_short.mp3"), pre_ms=80, max_ms=340)
    whoosh_m = trim_to_peak(decode_stereo_48k(AUDIO_DIR / "bsb_whoosh.mp3"), pre_ms=90, max_ms=420)
    clap = trim_to_peak(decode_stereo_48k(AUDIO_DIR / "bsb_clap.mp3"), pre_ms=3, max_ms=160)
    sub = synth_sub_thud(145.0, 44.0, 0.22)
    hs_ping = synth_headshot_ping()
    pop_lo = synth_soft_pop(420.0)
    pop_hi = synth_soft_pop(680.0)

    # Opening click on bar 1 beat 0 (f96) + seam air pass
    place(sfx, whoosh_s, 84, gain=0.22, pan=0.0)
    place(sfx, mouse, 96, gain=0.58, pan=0.0)
    place(sfx, sub, 96, gain=0.36, pan=0.0)

    # Scene 1: FPS Aim 3 real headshot kills (synced to render_film.py FPS_SHOT_FRAMES)
    for f, p in [(144, -0.15), (216, 0.18), (288, -0.05)]:
        place(sfx, whoosh_s, f - 10, gain=0.14, pan=p)
        place(sfx, clap, f, gain=0.32, pan=p)
        place(sfx, hs_ping, f, gain=0.24, pan=p)
        place(sfx, sub, f, gain=0.30, pan=0.0)

    # FPS -> Chess coarse_cut pixel collapse (f366..384)
    place(sfx, whoosh_m, 362, gain=0.26, pan=0.0)

    # Scene 2: Chess 10 legal half-moves (f396 + k*28, land at +22)
    for k in range(10):
        land_f = 396 + k * 28 + 22
        pan = -0.18 if k % 2 == 0 else 0.18
        is_cap = k in (5, 6, 8, 9)  # exd4, Nxd4, Nxc6, bxc6
        place(sfx, mouse, land_f, gain=0.28 if is_cap else 0.19, pan=pan)
        if is_cap:
            place(sfx, pop_lo, land_f, gain=0.22, pan=pan)

    # Chess -> "Seven worlds." halftone sweep (f696..752)
    place(sfx, whoosh_m, 694, gain=0.26, pan=-0.2)

    # Scene 3: Tetris 8 placements (f768 + k*24, hard-drop land at +16) + double clear smash
    for k in range(8):
        land_f = 768 + k * 24 + 16
        place(sfx, key, land_f - 10, gain=0.11, pan=-0.1)
        place(sfx, sub, land_f, gain=0.20 if k < 7 else 0.42, pan=0.0)
        if k == 7:
            place(sfx, hs_ping, land_f, gain=0.26, pan=0.0)
            place(sfx, clap, land_f, gain=0.24, pan=0.0)

    # Tetris -> 2048 bands wipe (f960..984)
    place(sfx, whoosh_s, 956, gain=0.28, pan=0.25)

    # Scene 4: 2048 7 Expectimax moves (f984 + k*24)
    for k in range(7):
        f = 984 + k * 24
        pop = pop_hi if k in (2, 5, 6) else pop_lo
        place(sfx, pop, f + 4, gain=0.22 + 0.02 * k, pan=(-0.15 if k % 2 else 0.15))

    # Scene 5: Minesweeper click (f1176) + BFS flood-fill ripples
    place(sfx, mouse, 1176, gain=0.45, pan=0.0)
    for ring in range(1, 5):
        place(sfx, synth_soft_pop(460 + ring * 95, 0.07), 1176 + ring * 10, gain=0.15, pan=0.0)

    # Scene 6: Connect 4 final winning drops (f1296..1344)
    for k, df in enumerate([1292, 1306, 1320, 1334, 1344]):
        place(sfx, sub, df + 6, gain=0.18 if k < 4 else 0.36, pan=-0.1 + 0.05 * k)
    place(sfx, hs_ping, 1350, gain=0.22, pan=0.0)

    # Scene 7: Sudoku crisp ticks
    for k in range(5):
        place(sfx, key, 1378 + k * 11, gain=0.12, pan=-0.2 + 0.1 * k)

    # Scene 8: 7-world peak flash clicks (f1440..1482)
    for k in range(7):
        place(sfx, key, 1440 + k * 6, gain=0.16, pan=-0.3 + 0.1 * k)

    # Dramatic silence entry + "Built for RLVR." gentle air settle (f1488)
    place(sfx, whoosh_s, 1484, gain=0.12, pan=0.0)

    # Scene 9: "One harness." alternates snaps (f1536, f1568, f1600)
    for f in (1536, 1568, 1600):
        place(sfx, key, f, gain=0.20, pan=0.0)

    # Scene 10: Final halftone reveal -> NOCA Game lock (f1632) + reticle dot settle (f1666)
    place(sfx, whoosh_m, 1630, gain=0.22, pan=0.0)
    place(sfx, pop_hi, 1666, gain=0.18, pan=0.08)

    mix = music + sfx
    # Soft limiter pre-loudnorm so transients stay punchy
    mix = np.tanh(mix * 1.05) / 1.05
    write_wav_f32_to_s16(OUT_RAW, mix)

    # Two-pass EBU R128 loudnorm targeting -14.5 LUFS, TP -1.2 dBTP
    p1 = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "info", "-y", "-i", str(OUT_RAW),
            "-af", "loudnorm=I=-14.5:TP=-1.2:LRA=9:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True, text=True, check=True,
    )
    txt = p1.stderr
    jstart = txt.rfind("{")
    jend = txt.rfind("}") + 1
    stats = json.loads(txt[jstart:jend])
    af = (
        f"loudnorm=I=-14.5:TP=-1.2:LRA=9:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true"
    )
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(OUT_RAW), "-af", af, "-ar", str(SR), "-ac", "2", str(OUT_WAV)],
        check=True,
    )
    print(f"BUILT {OUT_WAV} ({OUT_WAV.stat().st_size / 1024 / 1024:.2f} MiB) | pre-loudnorm I={stats['input_i']} LUFS TP={stats['input_tp']} dBTP")


if __name__ == "__main__":
    main()
