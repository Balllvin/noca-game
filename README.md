# NOCA Game

NOCA Game is a standalone gaming agent, true mouse and keyboard tool runtime, multi-game verifiable RL environment suite, and Colab `Dr. GRPO` + `BS-D-1.2-Flash` + per-game LoRA pipeline starting fresh from `google/gemma-4-E2B-it`.

It starts from the base Gemma-4 E2B instruction model because NOCA 1.2 (`noca12_polish_dpo`) forgot `58.6 pp` of multi-doc reasoning compared to base E2B on matched `v4_hard` IDs (`173/373` vs `129/373`), spammed `terminate` (`251` calls vs `45` in NOCA 1.0), and leaked `<|tool_response>` stop boundaries (`49` stops across 718 eval tasks). Every bug identified in the NOCA 1.0 to 1.2 post-mortem is fixed structurally here.

## Architecture

- `harness/protocol.py`: Unified `game_control` schema (`mouse_move_abs`, unbounded relative `mouse_move_rel`, `mouse_button` down/up/click, `mouse_wheel`, simultaneous multi-key `key_state`, batched 1..16 `action_seq` micro-ticks, `wait_ms`, `noop`, zero `terminate` tool) plus stateful `InputState`.
- `harness/gemma4_format.py`: Image-before-text Gemma-4 chat formatter matching `gemma4-mac-infer`'s `src/g4_chat.c`, duplicate-key-rejecting DSL/JSON parser with retry hints, observable-only HUD prompt linter, repetition-loop detector, and loss mask that explicitly supervises `<|tool_response>` and `<tool_response|>` delimiters (zero `-100` masking bug).
- `harness/env_base.py`: `GameEnv`, `GameObs`, `StepResult`, bounded `reward_breakdown`, disjoint `train` / `val` / `sealed_eval` seed helpers, and compact deterministic `ReplayRecord` (no multi-GB raw video stored by default).
- `harness/adapter_runtime.py` and `adapters/registry.py`: Per-game LoRA adapter registry (`chess`, `2048`, `minesweeper`, `tetris`, `fps_aim_cs2`, `connect4`, `sudoku`), schema SHA-256 checks, KV-invalidating hot-swap state, and latency budgets grounded in measured Apple M5 Pro `gemma4-mac-infer` throughput.
- `harness/live_runner.py`: Stdlib OpenAI/`gemma4-mac-infer` runner enforcing physics-only limits (`max_seq_len=0`, `enable_thinking=True`, `repeat_penalty=1.0`, zero `max_tokens` clamp) with recoverable retry hints and loop aborts.
- `envs/board/`: Pixel-rendered 2048, Chess (Stockfish 18 subprocess over UCI, GPL-3.0 boundary), Connect-4, and Sudoku.
- `envs/action/`: Pixel-rendered Minesweeper, Tetris, FPS Aim/Counter-Strafe Trainer (visible HUD + relative mouselook + simultaneous `WASD`), and real CS2/CS:GO replay adapter.
- `datasets/`, `training/`, `benchmarks/`: Verified Hugging Face catalog, SHA-256 SQLite decontamination, pre-upload `BS-D-1.2-Flash` curation (`prefix_cache_mb=0`, `num_workers=1`, `per_type_temp`), bug-free `Dr. GRPO` (`const_norm`, no `log_rc` clamp, zero reward inversion), mandatory gold round-trip verifier CI, Colab sequential runner (`<= 28 MB` up, `<= 100 MB` down), and matched-ID Base E2B leaderboard scripts.

## Key invariants

1. Physics-only context and generation limits (`max_seq_len=0`, no fixed `max_new_tokens`, `enable_thinking=True`, `think_budget=None`, `trunc_penalty=0.0`, `loop_penalty=1.0`, `repeat_penalty=1.0`). Runaways stop only on `detect_repetition_loop`.
2. Zero policy GPU work on local Mac Metal. All policy SFT, RL rollouts, and evals run on Colab GPUs. Local Mac CPU runs tests, verifiers, rendering, baselines, and zero-VRAM-cost `BS-D-1.2-Flash` (`INT8`, `mode="isolated"`, `prefix_cache_mb=0`, `num_workers=1`, request key `"state"`, `per_type_temp` passed on `Decider.decide()`).
3. Observable-only prompts. Prompts cannot request unrendered HUD numbers (such as HP, armor, ammo, or xyz coordinates when no HUD is rendered) or hidden simulator state.
4. No `terminate` tool bias. Episodes end strictly on environment win, loss, draw, or round end.
5. No post-RL SFT polish and no `-100` masking on `<|tool_response>` delimiters.
6. Mandatory `<= 5.0%` official refusal gate and matched-ID `google/gemma-4-E2B-it` baseline on every eval report.

## Docs

- [docs/DESIGN.md](docs/DESIGN.md): Architecture diagram, tick-rate latency viability math, verified dataset summary, and hot-loop Rust note.
- [docs/NOCA_LESSONS_APPLIED.md](docs/NOCA_LESSONS_APPLIED.md): 1:1 checklist mapping each NOCA 1.0 to 1.2 post-mortem finding to the code enforcing its fix here.

## Run harness unit tests (CPU only)

```bash
pytest -q tests/test_harness.py
```

## Third-party boundaries

- `/opt/homebrew/bin/stockfish` (Stockfish 18) is GPL-3.0 and invoked strictly as an external subprocess over UCI pipes. No Stockfish source code is linked into Python modules.
- Base model `google/gemma-4-E2B-it` and external Hugging Face datasets carry their own licenses recorded in `datasets/hf_catalog.json`.
