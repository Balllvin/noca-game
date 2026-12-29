# NOCA Game Benchmarks & Honest Leaderboard

All policy model evaluations run strictly on Colab GPUs against matched task IDs with `google/gemma-4-E2B-it` (`Base E2B`) always shown alongside every candidate checkpoint. Official false-refusal gate: `<= 5.0%`.

- Split: `val`
- Base E2B status: `pending_colab_gpu_eval`

## CPU Oracle vs Random vs Base E2B (Matched IDs)

| Game | Tick Hz | Base E2B | Random Reward (Legal %) | Oracle Reward (Legal %) | Oracle - Random | Env Step ms | Refusal Gate (<=5%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `chess` | 1 | pending (Colab) | 0.000 (16.7%) | 4.000 (100.0%) | +4.000 | 11.61 | pending |
| `2048` | 1 | pending (Colab) | 4.073 (94.4%) | 4.933 (100.0%) | +0.861 | 7.93 | pending |
| `connect4` | 1 | pending (Colab) | 1.879 (100.0%) | 6.000 (100.0%) | +4.121 | 7.45 | pending |
| `sudoku` | 1 | pending (Colab) | 0.685 (61.1%) | 4.965 (100.0%) | +4.281 | 7.35 | pending |
| `minesweeper` | 1 | pending (Colab) | 1.199 (80.0%) | 6.142 (100.0%) | +4.942 | 4.79 | pending |
| `tetris` | 20 | pending (Colab) | 0.414 (100.0%) | 6.167 (100.0%) | +5.753 | 3.40 | pending |
| `fps_aim` | 20 | pending (Colab) | 0.483 (100.0%) | 5.214 (100.0%) | +4.731 | 4.35 | pending |

## Latency & Tick-Rate Reality Sheet

- Assumption: `gemma4-mac-infer ngram+assistant Q8_0 B=4 ~245.1 tok/s avg decode (~324.6 json_tool); ~140-220 output tok/turn -> ~570-900 ms/turn`
- Turn-based (direct VLM turn OK): `chess, 2048, connect4, sudoku, minesweeper`
- Real-time (requires `action_seq` micro-tick batching): `tetris (20 Hz via 8-tick action_seq), fps_aim (20 Hz trainer / 60 Hz CS2 replay via 16-tick action_seq, ~1-2 Hz VLM turn rate without reactive C++ controller)`

## Immutable Eval Storage

Every completed model evaluation writes to `benchmarks/runs/<tag>_<sha12>/` with `SHA256SUMS.txt` and refuses overwriting existing run directories.
