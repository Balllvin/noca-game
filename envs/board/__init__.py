"""Verifiable pixel-rendered board and puzzle RL game environments."""

from envs.board.chess_engine import ChessBoard, Move, START_FEN
from envs.board.game_2048 import Game2048Env, apply_move, expectimax_score_actions
from envs.board.game_chess import ChessEnv, move_to_action_batch, square_center_px
from envs.board.game_connect4 import Connect4Env, Connect4Solver, column_center_px
from envs.board.game_sudoku import (
    SudokuEnv,
    cell_center_px,
    choose_oracle_cell,
    count_solutions,
    generate_unique_puzzle,
    sudoku_action_batch,
)
from envs.board.stockfish_uci import EngineAnalysis, StockfishEngine, find_stockfish_binary

__all__ = [
    "ChessBoard",
    "ChessEnv",
    "Connect4Env",
    "Connect4Solver",
    "EngineAnalysis",
    "Game2048Env",
    "Move",
    "START_FEN",
    "StockfishEngine",
    "SudokuEnv",
    "apply_move",
    "cell_center_px",
    "choose_oracle_cell",
    "column_center_px",
    "count_solutions",
    "expectimax_score_actions",
    "find_stockfish_binary",
    "generate_unique_puzzle",
    "move_to_action_batch",
    "square_center_px",
    "sudoku_action_batch",
]
