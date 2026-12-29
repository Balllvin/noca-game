#!/usr/bin/env python3
"""Comprehensive CPU CI test suite for NOCA Game training, curation, decontam, and benchmarks.

Covers ALL 10 mandatory invariants from the NOCA 1.0-1.2 forensic post-mortem:
  (a) Gold round-trip verifier CI gate passes 100.0% across all 7 games + CS2 fixture.
  (b) Zero reward inversion (failed non-looping sibling NEVER receives adv > 0).
  (c) Identical Dr. GRPO gradients across arbitrary micro-batch splits (const_norm).
  (d) Zero log_rc.clamp(-5, 5) — exact unclamped k3 KL gradient at log_rc > 5 nats.
  (e) Step-150 collapse abort triggers (tau_2=0.50).
  (f) <|tool_response> tokens are NOT masked to -100.
  (g) BS-D-1.2-Flash uses prefix_cache_mb=0, num_workers=1, per_type_temp, "state",
      no premature bsd12_curated=true, and ignores the 4 high-FP probes as vetoes.
  (h) decontam.py enforces mandatory file_sha256, catches duplicate file_sha256,
      sealed_eval ID/image/shingle leaks, and fixes the autocad-bench task_name bug.
  (i) hf_catalog.json matches @game-scout (#104) verified HTTP 200 repo IDs verbatim
      and excludes RekaAI/CS2-10k, blanchon/opencs2, AceAction/AceAction-5M.
  (j) bdm_dpo suffix invariance (prefix grad == 0), step/EMA KL brake, NaN skip order,
      synthetic strip rejection, and 15-20% anchor mix check.
"""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training"
DATASETS_DIR = REPO_ROOT / "datasets"
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
for p in (REPO_ROOT, TRAINING_DIR, DATASETS_DIR, BENCHMARKS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bdm_dpo  # noqa: E402
import bsd_shaper  # noqa: E402
import build_stage1_trunk  # noqa: E402
import colab_serial  # noqa: E402
import common  # noqa: E402
import curate_bsd  # noqa: E402
import decontam  # noqa: E402
import drgrpo_loss  # noqa: E402
import fetch_hf_datasets  # noqa: E402
import gold_roundtrip_ci  # noqa: E402
import rl_per_game  # noqa: E402
import run_game_bench  # noqa: E402
import sft_stage1  # noqa: E402


# Exact verified HTTP 200 non-takedown non-empty repo IDs from @game-scout (#104).
SCOUT_VERIFIED_IDS = frozenset({
    "wangyz1999/X-EGO-CS",
    "ArnieRamesh/CounterStrike-Dataset",
    "ArnieRamesh/CounterStrike-1K-sample",
    "ArnieRamesh/CounterStrike-1K",
    "TeaPearce/CounterStrike_Deathmatch",
    "YeyingLab/CrossFPS-train",
    "blanchon/opencs2_dataset_demo",
    "blanchon/opencs2_dataset",
    "blanchon/opencs2_dataset_wds",
    "CS2CD/CS2CD.Counter-Strike_2_Cheat_Detection",
    "cs2povarchive/cs2-demos",
    "VideoGUI/VideoGUI-Action",
    "markov-ai/gaming-500-hours",
    "CraftJarvis/minecraft-grounding-action-dataset",
    "CraftJarvis/minecraft-vla-sft",
    "p-doom/openai-minecraft-dataset",
    "Masao-Taketani/vizdoom-inference-pixel-dataset",
    "Yunncheng/gamewam-vizdoom",
    "farama-minari/atari",
    "p-doom/atari-pong-dataset",
    "olamlabs/factorio-bench",
    "Lichess/chess-puzzles",
    "Lichess/chess-position-evaluations",
    "Lichess/standard-chess-games",
    "manoletre/chess-positions-stockfish-120k",
    "HillPhelmuth/Chess-Stockfish-BestMove-Messages",
    "Joeyfully/chess-stockfish-il-10m-d10-mpv5",
    "LKForge/minesweeper-solver-benchmark",
    "CL-From-Nothing/minesweeper_offline_14K",
    "JonesLin/next-jev-tetris-decisions-10k",
    "DedeProGames/lm-tetris-arena-results",
    "Ritvik19/Sudoku-Dataset",
    "Lexski/sudoku-image-recognition",
    "sapientinc/sudoku-extreme",
    "SZLHOLDINGS/cram-sudoku-extreme-sft-v1",
    "arena-education/connect4-pons-eval",
    "JuliaLapiuk/connect4-eval-gen2-data",
    "tomo202/connect4_large-1-recut",
    "Emulated-Inc/sokoban-boxoban",
    "shizhuo2/sokoban-diversity-trajectories",
    "openenv/wordle-tool-calls-sft",
    "DeeperGame/game-2048",
    "Occupying-Mars/snake-game",
})

EXCLUDED_BROKEN_IDS = frozenset({
    "RekaAI/CS2-10k",
    "blanchon/opencs2",
    "AceAction/AceAction-5M",
})


class _FakeBsdDecider:
    """Deterministic fake BS-D-1.2-Flash stub checking exact call contract."""

    def __init__(self, *, quality: float = 3.0, efficiency: float = 3.0, fail_mode: str = "none_success") -> None:
        self.calls: list[dict[str, Any]] = []
        self.quality = quality
        self.efficiency = efficiency
        self.fail_mode = fail_mode

    def decide(self, request: dict[str, Any], *, per_type_temp: dict[str, float] | None = None, temperature: float | None = None) -> dict[str, Any]:
        assert "state" in request, "BS-D payload MUST use 'state' key!"
        assert per_type_temp is not None, "BS-D decide() MUST forward per_type_temp!"
        assert set(per_type_temp.keys()) == {"noul", "score", "choice"}
        self.calls.append({"request": request, "per_type_temp": dict(per_type_temp)})
        return {
            "answers": {
                "is_solution_verified": {"type": "noul", "noul": 0.9},
                "trajectory_quality_score": {"type": "score", "score": self.quality},
                "reasoning_efficiency_score": {"type": "score", "score": self.efficiency},
                "dominant_failure_mode": {"type": "choice", "choice": self.fail_mode, "probabilities": {self.fail_mode: 0.9}},
            }
        }

    def close(self) -> None:
        pass


# (a) Mandatory Pre-RL Gold Round-Trip Verifier CI Gate (all 7 games + CS2 fixture)
def test_a_gold_roundtrip_verifier_gate_all_games() -> None:
    report = gold_roundtrip_ci.run_gold_roundtrip_ci(seeds=(1, 2), require_all_envs=True)
    assert report["all_passed"] is True, json.dumps(report, indent=2)
    assert report["games_checked"] == 8  # 7 playable games + CS2 replay fixture
    assert report["pass_rate"] == 1.0
    assert report["passed_actions"] == report["total_actions"] > 0


# (b) Zero reward inversion: failed non-looping sibling NEVER receives adv > 0
def test_b_zero_reward_inversion_all_fail_and_mixed_groups() -> None:
    # Negative rewards strictly rejected.
    with pytest.raises(ValueError, match="non-negative"):
        drgrpo_loss.compute_zero_inversion_advantages([
            {"group_id": "g0", "strict_passed": False, "loop_detected": False, "shaped_reward": -1.0}
        ])

    # All-fail group with loop (0.0) + fatal fail (0.0) + near-miss fail (0.18).
    eps = [
        {"group_id": "g1", "strict_passed": False, "loop_detected": True, "eff_loop": True, "shaped_reward": 0.0},
        {"group_id": "g1", "strict_passed": False, "loop_detected": False, "eff_loop": False, "shaped_reward": 0.0},
        {"group_id": "g1", "strict_passed": False, "loop_detected": False, "eff_loop": False, "shaped_reward": 0.18},
        {"group_id": "g1", "strict_passed": False, "loop_detected": False, "eff_loop": False, "shaped_reward": 0.05},
    ]
    out = drgrpo_loss.compute_zero_inversion_advantages(eps)
    for row in out:
        if not row["eff_loop"]:
            assert row["advantage"] <= 0.0, f"Reward inversion: {row}"
        else:
            assert row["advantage"] == 0.0

    # Mixed group: pass >= 1.0 gets positive adv; fail <= 0.20 gets negative adv.
    mixed = [
        {"group_id": "g2", "strict_passed": True, "loop_detected": False, "eff_loop": False, "shaped_reward": 1.12},
        {"group_id": "g2", "strict_passed": False, "loop_detected": False, "eff_loop": False, "shaped_reward": 0.15},
        {"group_id": "g2", "strict_passed": False, "loop_detected": True, "eff_loop": True, "shaped_reward": 0.0},
    ]
    m_out = drgrpo_loss.compute_zero_inversion_advantages(mixed)
    assert m_out[0]["advantage"] > 0.0
    assert m_out[1]["advantage"] < 0.0
    assert m_out[2]["advantage"] == 0.0

    # BS-D shaper never emits negative rewards & ignores is_looping_or_stuck probe.
    r_fail, loop_flag = bsd_shaper.compute_verifier_anchored_reward(
        strict_passed=False,
        loop_detected=False,
        bsd={"quality_score": 4.0, "efficiency_score": 4.0, "is_looping_or_stuck": 0.99, "overthinking_or_bloat": 0.99, "empty_or_blind_action": 0.99, "schema_or_arg_defect": 0.99},
        verify_reason="premature_terminate_chain",
    )
    assert r_fail == 0.0 and loop_flag is False
    r_pass, loop_pass = bsd_shaper.compute_verifier_anchored_reward(
        strict_passed=True,
        loop_detected=False,
        bsd={"quality_score": 4.0, "efficiency_score": 4.0, "overthinking_or_bloat": 1.0, "empty_or_blind_action": 1.0, "schema_or_arg_defect": 1.0, "is_looping_or_stuck": 1.0},
    )
    assert 1.0 <= r_pass <= 1.15 and loop_pass is False


# (c) Identical Dr. GRPO gradients across arbitrary micro-batch splits (const_norm)
def test_c_drgrpo_const_norm_microbatch_invariance() -> None:
    rng = np.random.default_rng(7)
    cur = [rng.normal(-1.0, 0.2, size=n) for n in (5, 19, 43, 12)]
    old = [c + rng.normal(0.0, 0.05, size=c.shape) for c in cur]
    ref = [c + rng.normal(0.0, 0.1, size=c.shape) for c in cur]
    advs = [0.6, -0.3, 0.2, -0.5]
    const_norm = float(sum(c.size for c in cur))

    full = drgrpo_loss.drgrpo_step_numpy(cur, old, ref, advs, const_norm=const_norm, beta_kl=0.04)
    part_a = drgrpo_loss.drgrpo_step_numpy(cur[:1], old[:1], ref[:1], advs[:1], const_norm=const_norm, beta_kl=0.04)
    part_b = drgrpo_loss.drgrpo_step_numpy(cur[1:3], old[1:3], ref[1:3], advs[1:3], const_norm=const_norm, beta_kl=0.04)
    part_c = drgrpo_loss.drgrpo_step_numpy(cur[3:], old[3:], ref[3:], advs[3:], const_norm=const_norm, beta_kl=0.04)

    assert np.isclose(full["loss"], part_a["loss"] + part_b["loss"] + part_c["loss"], atol=1e-12, rtol=1e-12)
    split_grads = part_a["grads"] + part_b["grads"] + part_c["grads"]
    for g_full, g_split in zip(full["grads"], split_grads):
        assert np.allclose(g_full, g_split, atol=1e-12, rtol=1e-12)


# (d) Zero log_rc clamp (exact gradient preserved above 5 nats + AST check)
def test_d_zero_log_rc_clamp() -> None:
    for delta in (8.0, 12.0):
        cur = [np.array([-10.0], dtype=np.float64)]
        old = [np.array([-10.0], dtype=np.float64)]
        ref = [np.array([-10.0 + delta], dtype=np.float64)]
        res = drgrpo_loss.drgrpo_step_numpy(cur, old, ref, [0.0], const_norm=1.0, beta_kl=0.04)
        expected_grad = -0.04 * (np.exp(delta) - 1.0)
        assert res["max_abs_log_rc"] == pytest.approx(delta)
        assert res["grads"][0][0] == pytest.approx(expected_grad, rel=1e-10)
        # Verify finite-difference parity!
        eps = 1e-6
        plus = drgrpo_loss.drgrpo_step_numpy([cur[0] + eps], old, ref, [0.0], const_norm=1.0, beta_kl=0.04)["loss"]
        minus = drgrpo_loss.drgrpo_step_numpy([cur[0] - eps], old, ref, [0.0], const_norm=1.0, beta_kl=0.04)["loss"]
        assert (plus - minus) / (2 * eps) == pytest.approx(expected_grad, rel=1e-6)

    src = (TRAINING_DIR / "drgrpo_loss.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("clamp", "clip"):
            for arg in node.args:
                if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub) and isinstance(arg.operand, ast.Constant):
                    if arg.operand.value in (5, 5.0):
                        raise AssertionError(f"Forbidden clamp/clip(-5) call found at line {node.lineno}: {ast.unparse(node)}")


# (e) Step-150 collapse abort triggers (tau_2=0.50) + save_every <= wave_steps
def test_e_step150_collapse_abort_and_save_every() -> None:
    mon = drgrpo_loss.CollapseMonitor(collapse_step=150, tau_2=0.50, init_entropy=1.2)
    abort_early, _ = mon.update(step=100, pass_rate=0.40, entropy=1.0, mean_kl=0.001, max_lp_diff=0.2)
    assert abort_early is False
    abort_150, why = mon.update(step=150, pass_rate=0.42, entropy=1.0, mean_kl=0.001, max_lp_diff=0.2)
    assert abort_150 is True and "step_150_collapse_abort" in why

    with pytest.raises(ValueError, match="save_every"):
        drgrpo_loss.DrGrpoConfig(wave_steps=16, save_every=20).validate()
    drgrpo_loss.DrGrpoConfig(wave_steps=16, save_every=8).validate()

    # Batch collapse metric aggregation (token-weighted mean entropy/KL, max |lp_diff|).
    b_ent, b_kl, b_max = rl_per_game.aggregate_batch_collapse_metrics([
        {"tokens": 10, "entropy": 1.0, "mean_kl": 0.002, "max_lp_diff": 0.9},
        {"tokens": 30, "entropy": 2.0, "mean_kl": 0.006, "max_lp_diff": 0.3},
    ])
    assert b_ent == pytest.approx(1.75)
    assert b_kl == pytest.approx(0.005)
    assert b_max == pytest.approx(0.9)
    rl_src = (TRAINING_DIR / "rl_per_game.py").read_text(encoding="utf-8")
    assert "old_lp = ref_lp.detach()" not in rl_src
    assert "cached_old_lp" in rl_src


# (f) <|tool_response> NOT masked to -100
def test_f_tool_response_not_masked_to_minus_100() -> None:
    token_ids = [10, 11, 12, 99001, 20, 21, 99002, 30]
    labels = common.build_supervised_labels(
        token_ids,
        assistant_spans=[(2, 8)],
        tool_response_token_ids=(99001, 99002),
    )
    assert labels[0] == -100 and labels[1] == -100
    assert labels[3] == 99001 and labels[6] == 99002
    common.assert_tool_response_not_masked(token_ids, labels, (99001, 99002))

    # Even if outside span, build_supervised_labels preserves tool_response tokens.
    bad_labels = list(labels)
    bad_labels[3] = -100
    with pytest.raises(ValueError, match="illegally masked"):
        common.assert_tool_response_not_masked(token_ids, bad_labels, (99001, 99002))


# (g) BS-D-1.2-Flash runtime/AST checks + no premature bsd12_curated=true + HUD/dilution lint
def test_g_bsd_runtime_ast_and_curation_hygiene() -> None:
    # AST check: common.open_bsd12_decider passes prefix_cache_mb=0 and num_workers=1 explicitly.
    common_src = (TRAINING_DIR / "common.py").read_text(encoding="utf-8")
    tree = ast.parse(common_src)
    found_decider_call = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Decider":
            kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
            assert kw.get("prefix_cache_mb") == "0"
            assert kw.get("num_workers") == "1"
            assert kw.get("mode") == "'isolated'"
            assert kw.get("quant") == "'INT8'"
            found_decider_call = True
    assert found_decider_call

    with pytest.raises(ValueError, match="prefix_cache_mb=0"):
        common.open_bsd12_decider(prefix_cache_mb=1024)
    with pytest.raises(ValueError, match="num_workers=1"):
        common.open_bsd12_decider(num_workers=4)

    # Curation rejects premature stamp, unobservable HUD label, "do not think", missing tool_response, terminate chain.
    bad_rows = [
        {"id": "r1", "bsd12_curated": True, "prompt_text": "Play.", "completion_text": "ok"},
        {"id": "r2", "prompt_text": "CS2 (no HUD rendered). Report exact HP, Armor, Ammo.", "completion_text": "HP=100"},
        {"id": "r3", "prompt_text": "Solve quickly. Do not think.", "completion_text": "42"},
        {"id": "r4", "prompt_text": "Move.", "completion_text": "<|tool_call>call:game_control{}<tool_call|>"},
        {"id": "r5", "prompt_text": "Move.", "completion_text": "<|tool_call>call:terminate{}<tool_call|><|tool_call>call:terminate{}<tool_call|>"},
    ]
    good_row = {
        "id": "r_ok",
        "game_id": "2048",
        "strict_passed": True,
        "prompt_text": "Slide left on the 4x4 grid shown in pixels.",
        "completion_text": (
            "<|channel>thought\nCorner tile 64 sits top-left; sliding left merges 4+4.\n<channel|>"
            "<|tool_call>call:game_control{action:'key_state',key:'ArrowLeft',state:'tap'}<tool_call|>"
            "<|tool_response>{\"ok\":true}<tool_response|>"
        ),
    }
    fake = _FakeBsdDecider()
    temps = common.load_bsd_per_type_temp()
    kept, dropped, rep = curate_bsd.curate_rows(bad_rows + [good_row], decider=fake, per_type_temp=temps)
    assert len(kept) == 1 and kept[0]["id"] == "r_ok"
    assert kept[0]["bsd12_curated"] is True and "bsd12_scores" in kept[0]
    assert len(dropped) == 5
    assert len(fake.calls) == 1  # Only clean row hits BS-D.
    assert rep["bsd_config"]["prefix_cache_mb"] == 0
    assert rep["bsd_config"]["num_workers"] == 1
    assert set(rep["bsd_config"]["disabled_hard_veto_probes"]) == {
        "overthinking_or_bloat",
        "empty_or_blind_action",
        "schema_or_arg_defect",
        "is_looping_or_stuck",
    }

    # Unscored BS-D shaping never invents passed=True.
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "raw.jsonl.gz"
        out_p = Path(td) / "shaped.jsonl.gz"
        common.write_jsonl_any(in_p, [{"group_id": "g", "task_id": "t1", "game_id": "chess", "strict_passed": None, "loop_detected": False, "prompt_text": "p", "completion_text": "c"}])
        bsd_shaper.shape_rl_shard(in_p, out_p, decider=_FakeBsdDecider(quality=4.0))
        shaped_rows = common.read_jsonl_any(out_p)
        assert shaped_rows[0]["passed"] is None and shaped_rows[0]["shaped_reward"] == 0.0


# (h) decontam.py enforces mandatory file_sha256 & catches sealed_eval/denylist leaks
def test_h_decontam_sha256_and_sealed_leak_detection() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "decontam_index.sqlite"
        deny = Path(td) / "deny.json"
        deny.write_text(json.dumps({"task_names": ["task-001"], "gold_sha256": ["deadbeef" * 8]}), encoding="utf-8")
        with decontam.DecontamIndex(db) as idx:
            idx.add_denylist_json(deny)
            sealed_sha = hashlib.sha256(b"sealed-file").hexdigest()
            img_sha = hashlib.sha256(b"sealed-img").hexdigest()
            idx.add_sealed_entry(
                item_id="chess_sealed_0042",
                file_sha256=sealed_sha,
                image_sha256=img_sha,
                text="evaluate the tactical chess endgame position with knight fork on square e6",
                split="sealed_eval",
            )
            # Missing file_sha256 MUST raise ValueError!
            with pytest.raises(ValueError, match="MANDATORY"):
                idx.check_candidate(file_sha256="", text="clean unique text")

            # Duplicate file_sha256 caught.
            hits_sha = idx.check_candidate(file_sha256=sealed_sha, text="unrelated")
            assert any(h.reason == "duplicate_file_sha256" for h in hits_sha)

            # Sealed ID caught.
            hits_id = idx.check_candidate(file_sha256="a" * 64, item_id="chess_sealed_0042")
            assert any("sealed_id_overlap" in h.reason for h in hits_id)

            # Image SHA caught.
            hits_img = idx.check_candidate(file_sha256="b" * 64, image_sha256=img_sha)
            assert any(h.reason == "duplicate_image_sha256" for h in hits_img)

            # 8-gram shingle caught.
            hits_sh = idx.check_candidate(
                file_sha256="c" * 64,
                text="prefix evaluate the tactical chess endgame position with knight fork suffix",
            )
            assert any(h.reason == "shingle_8gram_overlap" for h in hits_sh)

            # Fixed denylist catches bare "task-001" (broken AND-bug fixed!).
            hits_deny = idx.check_candidate(file_sha256="d" * 64, source_id="task-001")
            assert any(h.reason == "denied_task:task-001" for h in hits_deny)

            # Clean row passes.
            assert idx.check_candidate(file_sha256="e" * 64, item_id="train_001", text="unique minesweeper corner safe cell reveal") == []


# (i) hf_catalog.json matches @game-scout verified IDs verbatim
def test_i_hf_catalog_matches_scout_verified_ids() -> None:
    cat = fetch_hf_datasets.load_catalog()
    ids = {e["repo_id"] for e in cat["datasets"]}
    assert ids == SCOUT_VERIFIED_IDS, f"Diff: extra={ids - SCOUT_VERIFIED_IDS} missing={SCOUT_VERIFIED_IDS - ids}"
    assert ids.isdisjoint(EXCLUDED_BROKEN_IDS)
    # Verify streaming cap protects against 11 TB pulls.
    cs_entry = fetch_hf_datasets.resolve_entry(cat, "blanchon/opencs2_dataset")
    plan = fetch_hf_datasets.build_safe_fetch_plan(cs_entry, max_rows=500)
    assert plan["streaming"] is True and plan["hard_cap_gb"] <= 2.0
    with pytest.raises(KeyError, match="NOT in verified"):
        fetch_hf_datasets.resolve_entry(cat, "RekaAI/CS2-10k")


# (j) bdm_dpo suffix invariance, step/EMA KL brake, NaN order, synthetic strip ban, anchor mix
def test_j_bdm_dpo_invariants_and_colab_guards() -> None:
    c_ids = [1, 2, 3, 4, 10, 11, 12]
    r_ids = [1, 2, 3, 4, 20, 21]
    cm, rm, div = bdm_dpo.build_suffix_mask(c_ids, r_ids)
    assert div == 4
    assert np.all(cm[:4] == 0.0) and np.all(cm[4:] == 1.0)
    assert np.all(rm[:4] == 0.0) and np.all(rm[4:] == 1.0)

    # Identical sequences -> empty suffix mask -> P2-m3 guard rejects!
    with pytest.raises(ValueError, match="Empty suffix mask"):
        bdm_dpo.build_suffix_mask([1, 2, 3], [1, 2, 3])

    pc = np.array([-1.0, -1.0, -1.0, -1.0, -0.5, -0.4, -0.6])
    pr = np.array([-1.0, -1.0, -1.0, -1.0, -0.9, -0.8])
    rc = np.array([-1.2, -1.2, -1.2, -1.2, -0.7, -0.5, -0.7])
    rr = np.array([-1.2, -1.2, -1.2, -1.2, -0.8, -0.7])
    out = bdm_dpo.bdm_dpo_step_numpy(pc, pr, rc, rr, cm, rm, beta=0.10, kl_beta=0.08, lambda_nll=0.25)
    # Prefix gradients MUST be strictly 0.0!
    assert np.all(out["grad_pol_chosen"][:4] == 0.0)
    assert np.all(out["grad_pol_rejected"][:4] == 0.0)
    assert np.any(out["grad_pol_chosen"][4:] != 0.0)

    # Step & EMA KL brake catches single-step spike and ignores NaN before recording.
    brake = bdm_dpo.StepAndEmaKlBrake(step_kl_max=0.015, ema_kl_max=0.010, margin_cap_stop=3.80)
    s_nan, why_nan = brake.record_step(step=1, step_kl=0.001, margin=0.2, gnorm=float("nan"))
    assert s_nan is False and why_nan == "skipped_non_finite"
    assert brake.nan_skips == 1 and len(brake.recorded_steps) == 0
    s_ok, _ = brake.record_step(step=1, step_kl=0.005, margin=0.5, gnorm=0.8)
    assert s_ok is False
    s_spike, why_spike = brake.record_step(step=2, step_kl=0.022, margin=0.6, gnorm=0.9)
    assert s_spike is True and "step_kl_brake" in why_spike

    with pytest.raises(ValueError, match="strip_chained_terminate"):
        bdm_dpo.validate_dpo_pair({"pair_reason": "strip_chained_terminate", "chosen": "a", "rejected": "b"})
    with pytest.raises(ValueError, match="below required minimum"):
        bdm_dpo.validate_anchor_mix(5, 100)
    assert bdm_dpo.validate_anchor_mix(18, 82) == pytest.approx(0.18)

    # Physics-only & zero local Mac Metal policy guards.
    with pytest.raises(ValueError, match="max_seq_len"):
        common.assert_no_artificial_caps(max_seq_len=8192)
    with pytest.raises(ValueError, match="think_budget"):
        common.assert_no_artificial_caps(think_budget=512)
    with pytest.raises(RuntimeError, match="local Mac Metal"):
        common.assert_no_local_metal_policy_run("mps")

    # Zero post-RL SFT polish script exists.
    py_names = [p.name.lower() for p in TRAINING_DIR.glob("*.py")]
    assert not any("polish_sft" in n or "post_rl_sft" in n for n in py_names)

    # Colab serial guard: <= 28 MB upload, <= 100 MB download, forbid usage/sessions, receipt required.
    with pytest.raises(ValueError, match="forbidden"):
        colab_serial.validate_colab_argv(["usage"])
    with pytest.raises(ValueError, match="forbidden"):
        colab_serial.validate_colab_argv(["sessions"])
    with pytest.raises(ValueError, match="28 MB"):
        colab_serial.validate_colab_argv(["upload", "big.tar", "/content/big.tar"], local_size_bytes=29 * 1024 * 1024)
    with pytest.raises(ValueError, match="100 MB"):
        colab_serial.validate_colab_argv(["download", "/content/x", "x"], local_size_bytes=101 * 1024 * 1024)

    with tempfile.TemporaryDirectory() as td:
        shard = Path(td) / "rollout.jsonl.gz"
        receipt = Path(td) / "rollout.receipt.json"
        with gzip.open(shard, "wt", encoding="utf-8") as fh:
            fh.write("{}\n")
        with pytest.raises(FileNotFoundError, match="REFUSING"):
            colab_serial.safe_delete_staged_shard(shard, receipt)
        assert shard.exists()
        receipt.write_text(json.dumps({
            "durable_uri": "hf://datasets/balllvin/noca-game-rollouts/rollout.jsonl.gz",
            "sha256": colab_serial.sha256_file(shard),
            "upload_verified": True,
        }), encoding="utf-8")
        colab_serial.safe_delete_staged_shard(shard, receipt)
        assert not shard.exists()


def test_adapters_and_stage1_recipe_and_benchmark_guards() -> None:
    expected_adapters = ("chess", "2048", "minesweeper", "tetris", "fps_aim_cs2", "connect4", "sudoku")
    for name in expected_adapters:
        cfg_path = REPO_ROOT / "adapters" / name / "config.yaml"
        assert cfg_path.is_file(), f"Missing {cfg_path}"
        cfg = common.load_yaml_subset(cfg_path)
        assert cfg["policy_limits"]["max_seq_len"] == 0
        assert cfg["policy_limits"]["enable_thinking"] is True
        assert cfg["policy_limits"]["think_budget"] is None
        assert cfg["policy_limits"]["trunc_penalty"] == 0.0
        assert cfg["policy_limits"]["loop_penalty"] == 1.0
        assert cfg["bsd_shaping"]["prefix_cache_mb"] == 0
        assert cfg["bsd_shaping"]["num_workers"] == 1
        assert cfg["rl"]["post_rl_sft_polish"] is False
        assert cfg["rl"]["save_every"] <= cfg["rl"]["wave_steps"]
        assert cfg["promotion_gate"]["require_matched_base_e2b"] is True
        assert cfg["promotion_gate"]["refusal_gate_max"] <= 0.05

    recipe = build_stage1_trunk.build_stage1_mix_recipe(total_examples=10000, anchor_frac=0.18)
    assert 0.15 <= recipe["anchor_frac"] <= 0.20
    assert len(recipe["playable_game_oracles"]) == 7

    # Stage 1 rejects noca12_polish_dpo base.
    with pytest.raises(ValueError, match="noca12_polish_dpo"):
        sft_stage1.SftStage1Config(base_model="balllvin/noca12_polish_dpo").validate()

    # Refusal gate & immutable eval dir.
    assert run_game_bench.check_refusal_gate(0.05) is True
    assert run_game_bench.check_refusal_gate(0.051) is False
    with tempfile.TemporaryDirectory() as td:
        d1 = run_game_bench.create_immutable_eval_dir(Path(td), {"x": 1}, tag="test")
        assert (d1 / "SHA256SUMS.txt").is_file()
        with pytest.raises(FileExistsError):
            run_game_bench.create_immutable_eval_dir(Path(td), {"x": 1}, tag="test")
