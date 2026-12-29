"""Canonical per-game LoRA adapter registry for NOCA Game."""

from __future__ import annotations

from harness.adapter_runtime import AdapterRegistry, AdapterSpec, BASE_MODEL_ID

DEFAULT_ADAPTER_SPECS: dict[str, AdapterSpec] = {
    "chess": AdapterSpec(
        game_id="chess",
        adapter_path="adapters/chess/adapter_model.safetensors",
        base_model=BASE_MODEL_ID,
        lora_rank=32,
        lora_alpha=64,
        vision_tier=560,
        tick_hz=1,
        ticks_per_turn=1,
        avg_output_tokens=220,
        notes="Turn-based; Stockfish 18 UCI centipawn/WDL delta verifier.",
    ),
    "2048": AdapterSpec(
        game_id="2048",
        adapter_path="adapters/2048/adapter_model.safetensors",
        base_model=BASE_MODEL_ID,
        lora_rank=16,
        lora_alpha=32,
        vision_tier=560,
        tick_hz=1,
        ticks_per_turn=1,
        avg_output_tokens=140,
        notes="Turn-based; depth-2/3 expectimax regret verifier.",
    ),
    "minesweeper": AdapterSpec(
        game_id="minesweeper",
        adapter_path="adapters/minesweeper/adapter_model.safetensors",
        base_model=BASE_MODEL_ID,
        lora_rank=16,
        lora_alpha=32,
        vision_tier=560,
        tick_hz=1,
        ticks_per_turn=1,
        avg_output_tokens=170,
        notes="Turn-based; exact CSP logical deduction verifier.",
    ),
    "tetris": AdapterSpec(
        game_id="tetris",
        adapter_path="adapters/tetris/adapter_model.safetensors",
        base_model=BASE_MODEL_ID,
        lora_rank=16,
        lora_alpha=32,
        vision_tier=560,
        tick_hz=20,
        ticks_per_turn=8,
        avg_output_tokens=190,
        notes="Chunked micro-tick sequences; Dellacherie placement oracle.",
    ),
    "fps_aim_cs2": AdapterSpec(
        game_id="fps_aim_cs2",
        adapter_path="adapters/fps_aim_cs2/adapter_model.safetensors",
        base_model=BASE_MODEL_ID,
        lora_rank=32,
        lora_alpha=64,
        vision_tier=560,
        tick_hz=60,
        ticks_per_turn=16,
        avg_output_tokens=210,
        notes="True relative mouse_move_rel + WASD counter-strafe; 16-tick chunking; VLM cannot sustain 60 Hz reactive aiming alone.",
    ),
    "connect4": AdapterSpec(
        game_id="connect4",
        adapter_path="adapters/connect4/adapter_model.safetensors",
        base_model=BASE_MODEL_ID,
        lora_rank=16,
        lora_alpha=32,
        vision_tier=560,
        tick_hz=1,
        ticks_per_turn=1,
        avg_output_tokens=150,
        notes="Turn-based; alpha-beta minimax solver verifier.",
    ),
    "sudoku": AdapterSpec(
        game_id="sudoku",
        adapter_path="adapters/sudoku/adapter_model.safetensors",
        base_model=BASE_MODEL_ID,
        lora_rank=16,
        lora_alpha=32,
        vision_tier=1120,
        tick_hz=1,
        ticks_per_turn=1,
        avg_output_tokens=210,
        notes="Turn-based dense 9x9 grid; 1120 vision tier for digit legibility.",
    ),
}


def get_default_registry() -> AdapterRegistry:
    return AdapterRegistry(DEFAULT_ADAPTER_SPECS)
