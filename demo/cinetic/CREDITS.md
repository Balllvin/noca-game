# NOCA Game Cinetic Studio Film — Credits

Rendered with [Cinetic Studio 3.1](https://github.com/Leonxlnx/cinetic) (`lettering.py`, `kinetic.py`, `fx.py`, `rhythm.py`, `tempo.py`) using `skia-python`, `uharfbuzz`, `opencv-python-headless`, `numpy`, `scipy`, and `ffmpeg`.

## Music
- **"Cipher"** by Kevin MacLeod (https://incompetech.com)
  - Source: https://incompetech.com/music/royalty-free/index.html?isrc=USUAN1100844
  - License: Creative Commons Attribution 4.0 International (CC BY 4.0) — https://creativecommons.org/licenses/by/4.0/
  - Edits: Excerpted from `12.015s` to `39.215s` (150.00 BPM grid-aligned), brief duck at `24.78–25.56s`, crossfaded into the track's ending decay (`219.60–223.80s`), layered with foley, and loudness-normalized to `-14.5 LUFS`.

## Foley (CC0 1.0)
- [BigSoundBank](https://bigsoundbank.com/) recordings by Joseph Sardin (CC0 1.0 — https://creativecommons.org/publicdomain/zero/1.0/):
  - `s1742` Apple Magic Mouse single click (`bsb_mouse.mp3`)
  - `s2842` Typewriter key strike (`bsb_key.mp3`)
  - `s1800` / `s1801` Air pass / whoosh (`bsb_whoosh_short.mp3`, `bsb_whoosh.mp3`)
  - `s1011` Clapperboard snap transient (`bsb_clap.mp3`)
- Simple synthesized tactile pops/sub-thud accents generated procedurally in `build_audio.py`.

## Gameplay Data
- 100% live deterministic oracle traces recorded from `/Users/alvin/src/noca-game` (`FPSAimEnv`, `ChessEnv` with Stockfish 18 UCI GPL-3.0 subprocess, `TetrisEnv`, `Game2048Env`, `MinesweeperEnv`, `Connect4Env`, `SudokuEnv`). No trained policy weights claimed; training runs on Colab.

## Typography
- `Inter Display` / `Inter` (SIL Open Font License 1.1) and system `.SF NS Mono` for small live coordinates.
