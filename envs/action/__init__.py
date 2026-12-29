"""Action & real-time precision mouse+keyboard RL environments."""

from .cs2_replay_env import (
    HF_CS2_DATASETS,
    CS2ReplayEnv,
    HFDatasetSpec,
    ReplayFrame,
    generate_synthetic_cs2_fixture,
    get_dataset_spec,
    load_replay_jsonl,
    rows_to_action_batch,
    score_action_imitation,
    strip_unobservable_prompt_clauses,
)
from .game_fps_aim import FPSAimEnv, FPSActionSpec, wrap_angle_180
from .game_minesweeper import MinesweeperEnv, solve_minesweeper_constraints
from .game_tetris import TetrisEnv, dellacherie_score

__all__ = [
    "CS2ReplayEnv",
    "FPSAimEnv",
    "FPSActionSpec",
    "HF_CS2_DATASETS",
    "HFDatasetSpec",
    "MinesweeperEnv",
    "ReplayFrame",
    "TetrisEnv",
    "dellacherie_score",
    "generate_synthetic_cs2_fixture",
    "get_dataset_spec",
    "load_replay_jsonl",
    "rows_to_action_batch",
    "score_action_imitation",
    "solve_minesweeper_constraints",
    "strip_unobservable_prompt_clauses",
    "wrap_angle_180",
]
