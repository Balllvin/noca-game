# NOCA Game design and viability analysis

NOCA Game separates slow multimodal reasoning from fast input execution by pairing a single `google/gemma-4-E2B-it` base trunk, lightweight per-game LoRA adapters, and a batched `game_control` micro-tick protocol (`1..16` ticks per turn). The architecture handles turn-based games natively, plays chunked arcade games well, and explicitly bounds what a 2B VLM can and cannot do at 60 Hz FPS tick rates.

## System architecture

```mermaid
flowchart LR
    Base["google/gemma-4-E2B-it\n(Fresh base, not NOCA 1.2)"] --> Trunk["Stage 1 Gaming SFT Trunk\n(7 games + X-EGO-CS + 15-20% OCR/safety anchor)"]
    Trunk --> LoRA["Per-Game LoRA Adapters\n(chess, 2048, minesweeper, tetris,\nfps_aim_cs2, connect4, sudoku)"]
    LoRA --> Infer["Colab Rollout / Eval Server\nor Future gemma4-mac-infer\n(max_seq_len=0, Natural Thinking)"]
    Infer <--> Format["harness/gemma4_format.py\n(image-before-text, strict parser,\n<|tool_response> supervised)"]
    Format <--> Proto["harness/protocol.py\n(game_control + InputState:\nabs/rel mouse, held keys, 1..16 ticks)"]
    Proto <--> Envs["harness/env_base.py\nGameEnv Suite\n(envs/board + envs/action)"]
    Envs --> Gold["Gold Round-Trip Verifier CI\n(100.0% oracle pass gate)"]
    Envs --> Replay["Compact ReplayRecord\n(seed + actions, zero video blobs)"]
    Replay --> BSD["BS-D-1.2-Flash\n(INT8, isolated, prefix_cache_mb=0,\nnum_workers=1, per_type_temp)"]
    BSD --> GRPO["Colab Dr. GRPO Loop\n(const_norm, no log_rc clamp,\nzero reward inversion, <=5% refusal)"]
    GRPO --> LoRA
```

## Unified `game_control` contract

Every environment consumes the same single tool (`game_control`) with zero `null` fields and no `terminate` action:

- `mouse_move_abs(x, y)`: integer `capture_px` coordinates bounded strictly to `[0, width-1] x [0, height-1]` with zero out-of-bounds slack. Used by Chess, 2048, Minesweeper, Connect-4, and Sudoku.
- `mouse_move_rel(dx, dy, duration_ms?)`: unbounded signed pixel/count deltas for FPS mouselook. `InputState.accum_dx` and `accum_dy` never clamp to frame dimensions.
- `mouse_button(button, state, clicks?)`: `left`, `right`, or `middle` with `down`, `up`, or `click` (`clicks` 1..3 allowed only on `click`). Supports sustained fire, ADS zoom, and drags.
- `mouse_wheel(delta_x, delta_y)`: signed wheel scroll with at least one non-zero axis.
- `key_state(key, state, hold_ms?)`: canonicalized keys with `down`, `up`, or `tap` (`hold_ms` allowed only on `tap`). Tracks simultaneous held sets such as `W+D+Space+Ctrl+Shift` for strafing and counter-strafing.
- `wait_ms(ms)` and `noop()`: advance virtual time while preserving all held keys and buttons.
- Top-level `ticks`: `1..16` sequential micro-ticks (`{dt_ms, actions}` with `1..8` actions per tick and total batch duration `<= 10,000 ms`).

`state_id` is mandatory on every call so stale predictions against an earlier frame are rejected with a crisp retry hint instead of executing on the wrong board or target state.

## Viability analysis: turn-based vs 60 Hz FPS tick chunking

Numbers below use measured Apple M5 Pro `gemma4-mac-infer` baselines from `/Users/alvin/src/gemma4-mac-infer/README.md` (`NOCA-1.2-E2B-UD-Q4_K_XL`, `INT8` KV, `560` ViT `103 ms`, `1120` ViT `124 ms`, prefill `5,281 tok/s`, base decode `126.0 tok/s`, `ngram+assistant Q8_0 B=4` average `245.1 tok/s` and `json_tool` `324.6 tok/s`, plus `12 ms` runtime overhead and `320` prompt tokens). `assistant:B6` is a modeled extrapolation (`1.12x` above `B=4`) and is not a measured claim until benchmarked live.

| Game | Vision tier | Output tok | Target Hz | Ticks / turn | Turn latency (`hyb Q8 B=4`) | Effective Hz | Realtime factor | Viability |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `2048` | 560 | 140 | 1 | 1 | `746.8 ms` | `1.34 Hz` | `1.34x` | `turn_based` (comfortable) |
| `connect4` | 560 | 150 | 1 | 1 | `787.6 ms` | `1.27 Hz` | `1.27x` | `turn_based` (comfortable) |
| `minesweeper` | 560 | 170 | 1 | 1 | `869.2 ms` | `1.15 Hz` | `1.15x` | `turn_based` (comfortable) |
| `chess` | 560 | 220 | 1 | 1 | `1,073.2 ms` | `0.93 Hz` | `0.93x` | `turn_based` (comfortable) |
| `sudoku` | 1120 | 210 | 1 | 1 | `1,053.4 ms` | `0.95 Hz` | `0.95x` | `turn_based` (dense 9x9 grid) |
| `tetris` | 560 | 190 | 20 | 8 | `950.8 ms` | `8.41 Hz` | `0.42x` | `playable_chunked` |
| `fps_aim_cs2` | 560 | 210 | 60 | 16 | `1,032.4 ms` | `15.50 Hz` | `0.26x` | `playable_chunked` (open-loop ceiling) |

### What this table proves honestly

1. Turn-based games (Chess, 2048, Minesweeper, Connect-4, Sudoku) fit a Natural Thinking 2B VLM comfortably at ~0.75 to 1.07 seconds per decision with zero clock pressure.
2. Tetris fits well via `action_seq` chunking because a single placement commits a deterministic 6 to 10 key sequence (rotate, shift, hard-drop). Even at `0.42x` real-time at 20 Hz, lowering gravity or pausing between decisions makes full-strength play feasible.
3. Live 60 Hz FPS combat (CS2, Quake, Doom) hits a hard physics wall for a standalone thinking VLM. Even with `schema:B4` (`324.6 tok/s`, `822.5 ms` turn) and `16` micro-ticks per turn, the model executes open-loop for `267 ms` per chunk while waiting `822.5 ms` for the next frame (`0.26x` to `0.32x` real time). A human peeks, reacts, and corrects aim inside `150 to 250 ms`.
4. The practical path for true 60 Hz FPS is a two-tier loop: run `fps_aim_cs2` as a slow-time/turn-paused simulator during VLM RL to teach crosshair geometry, target selection, recoil sequences, and counter-strafing timing, then distill the fast reflex loop into a compact low-latency visual actor (`<16 ms/frame`) if live multiplayer speeds are required.

### Optional pure-Rust live hot-loop note

For offline RL training and turn-based evals, pure Python 3.11+ (`harness/`) has negligible overhead next to `~800 ms` VLM turns. Only move frame capture, `InputState` emission, and OS event injection (`CGEvent` / `uinput`) to a small pure-Rust daemon when building a real-time 60 Hz playtest loop, where Python GC pauses and GIL jitter affect 16.6 ms tick pacing.

## Verified external datasets and licenses

All Hugging Face repo IDs come from live HTTP verification (`datasets/hf_catalog.json` holds exact subsets and caps):

- Best CS2 source: `wangyz1999/X-EGO-CS` (`mit`, `420.2 GiB` total, stream/subset only). Unlike `ArnieRamesh/CounterStrike-Dataset` (HUD-less, `cc-by-nc-4.0`), `X-EGO-CS` renders the in-game HUD and includes 64 Hz `state_action/*.parquet` (`usercmd_mouse_dx/dy`, 25 binary keys, `buttons`, `health`, HUD timer alignment).
- Additional verified FPS/3D sources: `TeaPearce/CounterStrike_Deathmatch` (`mit`, CS:GO Dust2), `YeyingLab/CrossFPS-train` (`cc-by-nc-4.0`, gamepad actions, residual HUD cropped), `Masao-Taketani/vizdoom-inference-pixel-dataset` (`apache-2.0`, 23.5 GiB), `CraftJarvis/minecraft-grounding-action-dataset` (`mit`, 22.1 GiB).
- Verified board/puzzle sources: `Lichess/chess-puzzles` (`cc0-1.0`), `manoletre/chess-positions-stockfish-120k` (`cc0-1.0`), `HillPhelmuth/Chess-Stockfish-BestMove-Messages` (`mit`), `LKForge/minesweeper-solver-benchmark` (`mit`), `Ritvik19/Sudoku-Dataset` (`apache-2.0`), `Lexski/sudoku-image-recognition` (`cc0-1.0`), `arena-education/connect4-pons-eval` (`mit`), `JuliaLapiuk/connect4-eval-gen2-data` (`mit`), `tomo202/connect4_large-1-recut` (`apache-2.0`), `Emulated-Inc/sokoban-boxoban` (`apache-2.0`), `openenv/wordle-tool-calls-sft` (`apache-2.0`).
- Explicitly excluded broken or taken-down repos: `RekaAI/CS2-10k` (Valve takedown notice), `blanchon/opencs2` (HTTP 401), `AceAction/AceAction-5M` (empty `0.0 GiB` repo), `ArnieRamesh/CounterStrike-Dataset` for HUD-numeric prompts (HUD not rendered).

## Subprocess licensing boundary

`/opt/homebrew/bin/stockfish` (Stockfish 18) is GPL-3.0 and runs strictly as a separate process over stdin/stdout UCI pipes. No GPL code is imported or linked into NOCA Game Python packages.
