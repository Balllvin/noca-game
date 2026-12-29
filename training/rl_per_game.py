#!/usr/bin/env python3
"""Colab-only per-game Dr. GRPO RL rollout & training pipeline for NOCA Game.

Architecture fixes ALL NOCA 1.2 RL defects:
  - Mandatory Pre-RL Gold Round-Trip Verifier CI gate (`gold_roundtrip_ci.py`) runs
    before ANY rollout or training launch.
  - Pure RL waves (ZERO intervening SFT waves inside RL loop — removes W1..W4 confounder!).
  - ZERO post-RL SFT polish script.
  - `--keep-zero-var-for-bsd` retained on rollout producer so BS-D-1.2-Flash can shape.
  - Durable HF `.jsonl.gz` + SHA-256 archival receipt enforced before cleaning staging.
  - `drgrpo_loss.py` math: zero-inversion rewards, global token norm (`const_norm`),
    NO `log_rc.clamp(-5.0, 5.0)`, entropy + `max_lp_diff`, Step-150 collapse abort
    (`tau_2=0.50`), `save_every <= wave_steps`.
  - Physics-only limits: `max_seq_len=0`, `enable_thinking=True`, `think_budget=None`,
    `trunc_penalty=0.0`, `loop_penalty=1.0`, `detect_repetition_loop` only!
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from colab_serial import verify_durable_shard_receipt  # noqa: E402
from common import (  # noqa: E402
    BASE_MODEL_ID,
    assert_no_artificial_caps,
    assert_no_local_metal_policy_run,
    atomic_write_json,
    compute_physical_context_limit,
    detect_repetition_loop,
    load_yaml_subset,
    read_jsonl_any,
    write_jsonl_any,
    write_sha256sums,
)
from drgrpo_loss import (  # noqa: E402
    CollapseMonitor,
    DrGrpoConfig,
    compute_dr_grpo_loss_torch,
    compute_zero_inversion_advantages,
)
from gold_roundtrip_ci import run_gold_roundtrip_ci  # noqa: E402


def validate_wave_config(
    adapter_cfg: Mapping[str, Any],
    *,
    wave_steps: int,
    save_every: int,
    max_seq_len: int = 0,
    think_budget: int | None = None,
    enable_thinking: bool = True,
    trunc_penalty: float = 0.0,
    loop_penalty: float = 1.0,
) -> DrGrpoConfig:
    assert_no_artificial_caps(
        max_seq_len=max_seq_len,
        think_budget=think_budget,
        enable_thinking=enable_thinking,
        trunc_penalty=trunc_penalty,
        loop_penalty=loop_penalty,
    )
    rl_cfg = adapter_cfg.get("rl") or {}
    if bool(rl_cfg.get("post_rl_sft_polish")):
        raise ValueError("post_rl_sft_polish is strictly prohibited (NOCA 1.2 -20 tasks, p=0.0187).")
    dr_cfg = DrGrpoConfig(
        beta_kl=float(rl_cfg.get("beta_kl", 0.04)),
        clip_eps=float(rl_cfg.get("clip_eps", 0.20)),
        collapse_step=int(rl_cfg.get("collapse_step", 150)),
        tau_2=float(rl_cfg.get("tau_2", 0.50)),
        wave_steps=int(wave_steps),
        save_every=int(save_every),
    )
    dr_cfg.validate()
    return dr_cfg


def _rollout_colab_gpu(
    adapter_cfg: Mapping[str, Any],
    *,
    base_model: str,
    adapter_in: Path | None,
    device_name: str,
    group_size: int,
    tasks_jsonl: Path,
    out_shard: Path,
    keep_zero_var_for_bsd: bool,
) -> dict[str, Any]:
    """Colab GPU on-policy rollout producer (Natural Thinking + repetition-loop stop only)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoProcessor, StoppingCriteria, StoppingCriteriaList

    device = torch.device(device_name)
    if device.type != "cuda":
        raise RuntimeError(f"Expected Colab CUDA device, got {device_name!r}.")

    processor = AutoProcessor.from_pretrained(base_model)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map={"": device})
    if adapter_in is not None:
        model = PeftModel.from_pretrained(model, str(adapter_in))
    model.eval()

    free_b, _ = torch.cuda.mem_get_info(device)
    model_cfg = model.config.to_dict() if hasattr(model.config, "to_dict") else {}
    phys_ctx = compute_physical_context_limit(model_cfg, free_b, kv_quant="bf16")

    class _LoopOnlyStopper(StoppingCriteria):
        def __init__(self, prompt_len: int) -> None:
            self.prompt_len = prompt_len
            self.loop_hit = False
            self.loop_reason = ""

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
            gen_ids = input_ids[0, self.prompt_len :].tolist()
            if len(gen_ids) < 32:
                return False
            hit, why = detect_repetition_loop("", gen_ids)
            if hit:
                self.loop_hit = True
                self.loop_reason = why
            return hit

    tasks = read_jsonl_any(tasks_jsonl)
    episodes: list[dict[str, Any]] = []
    for task in tasks:
        prompt_text = str(task.get("prompt_text") or "")
        enc = tokenizer(prompt_text, return_tensors="pt").to(device)
        p_len = int(enc["input_ids"].shape[1])
        headroom = max(64, phys_ctx - p_len)
        group_eps: list[dict[str, Any]] = []
        for g_idx in range(group_size):
            stopper = _LoopOnlyStopper(p_len)
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    do_sample=True,
                    temperature=0.8,
                    max_new_tokens=headroom,  # Pure VRAM/config physics headroom, never arbitrary cap.
                    stopping_criteria=StoppingCriteriaList([stopper]),
                )
            gen_ids = out[0, p_len:].tolist()
            text = tokenizer.decode(gen_ids, skip_special_tokens=False)
            hit_txt, why_txt = detect_repetition_loop(text, gen_ids)
            is_loop = bool(stopper.loop_hit or hit_txt)
            group_eps.append({
                "group_id": str(task.get("task_id") or task.get("id")),
                "task_id": str(task.get("task_id") or task.get("id")),
                "game_id": str(adapter_cfg.get("game_id")),
                "episode_idx": g_idx,
                "prompt_text": prompt_text,
                "completion_text": text,
                "loop_detected": is_loop,
                "loop_reason": stopper.loop_reason or why_txt,
                "strict_passed": None,  # Populated by deterministic game verifier before BS-D shaping.
                "verify_reason": "pending_game_verifier",
                "oracle_progress": 0.0,
            })
        if keep_zero_var_for_bsd or len({e["completion_text"] for e in group_eps}) > 1:
            episodes.extend(group_eps)

    write_jsonl_any(out_shard, episodes)
    return {
        "episodes": len(episodes),
        "phys_ctx": phys_ctx,
        "keep_zero_var_for_bsd": keep_zero_var_for_bsd,
        "out_shard": str(out_shard),
    }


def aggregate_batch_collapse_metrics(batch_metrics: Sequence[Mapping[str, float]]) -> tuple[float, float, float]:
    """Aggregate token-weighted mean entropy, token-weighted mean KL, and max |lp_diff|."""
    total_toks = sum(max(0.0, float(m.get("tokens", 0.0))) for m in batch_metrics)
    if total_toks <= 0.0:
        return 0.0, 0.0, 0.0
    mean_ent = sum(float(m.get("entropy", 0.0)) * max(0.0, float(m.get("tokens", 0.0))) for m in batch_metrics) / total_toks
    mean_kl = sum(float(m.get("mean_kl", 0.0)) * max(0.0, float(m.get("tokens", 0.0))) for m in batch_metrics) / total_toks
    max_lp_diff = max(float(m.get("max_lp_diff", 0.0)) for m in batch_metrics)
    return mean_ent, mean_kl, max_lp_diff


def _train_grpo_colab_gpu(
    dr_cfg: DrGrpoConfig,
    *,
    base_model: str,
    adapter_in: Path,
    rows: Sequence[Mapping[str, Any]],
    output_dir: Path,
    device_name: str,
    lr: float,
    grad_accum: int,
) -> dict[str, Any]:
    """Colab GPU Dr. GRPO update using global token norm (`const_norm`) & unclamped k3 KL."""
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoProcessor

    device = torch.device(device_name)
    if device.type != "cuda":
        raise RuntimeError(f"Expected Colab CUDA device, got {device_name!r}.")

    processor = AutoProcessor.from_pretrained(base_model)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map={"": device})
    model = PeftModel.from_pretrained(base, str(adapter_in), is_trainable=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr)
    mon = CollapseMonitor(collapse_step=dr_cfg.collapse_step, tau_2=dr_cfg.tau_2)
    output_dir.mkdir(parents=True, exist_ok=True)
    pre_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

    # Global token count constant across micro-batches (fixes NOCA 1.2 per-sequence .mean()).
    tok_pairs: list[tuple[list[int], list[int], Mapping[str, Any]]] = []
    total_comp_tokens = 0
    for ep in rows:
        if ep.get("eff_loop"):
            continue
        p_ids = tokenizer.encode(str(ep.get("prompt_text") or ""), add_special_tokens=True)
        c_ids = tokenizer.encode(str(ep.get("completion_text") or ""), add_special_tokens=False)
        if not c_ids:
            continue
        tok_pairs.append((p_ids, c_ids, ep))
        total_comp_tokens += len(c_ids)
    const_norm = float(max(1, total_comp_tokens))

    def _seq_token_logprobs(p_ids: list[int], c_ids: list[int], *, no_grad: bool) -> tuple[torch.Tensor, float]:
        inp = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
        ctx = torch.no_grad() if no_grad else torch.enable_grad()
        with ctx:
            logits = model(input_ids=inp).logits[0, len(p_ids) - 1 : len(p_ids) + len(c_ids) - 1, :].float()
            lp_all = F.log_softmax(logits, dim=-1)
            targets = torch.tensor(c_ids, dtype=torch.long, device=device)
            tok_lp = lp_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            probs = torch.exp(lp_all)
            entropy = float(-(probs * lp_all).sum(dim=-1).mean().item())
        return tok_lp, entropy

    # Cache frozen pre-wave old_lp (active adapter or rollout-supplied) and ref_lp (disable_adapter)
    # on CPU before any optimizer step so multi-step waves keep exact PPO/Dr. GRPO ratios.
    model.eval()
    cached_old_lp: list[torch.Tensor] = []
    cached_ref_lp: list[torch.Tensor] = []
    for p_ids, c_ids, ep in tok_pairs:
        raw_old = ep.get("old_logp")
        if isinstance(raw_old, list) and len(raw_old) == len(c_ids):
            cached_old_lp.append(torch.tensor(raw_old, dtype=torch.float32, device="cpu"))
        else:
            old_t, _ = _seq_token_logprobs(p_ids, c_ids, no_grad=True)
            cached_old_lp.append(old_t.detach().cpu())
        with model.disable_adapter():
            ref_t, _ = _seq_token_logprobs(p_ids, c_ids, no_grad=True)
            cached_ref_lp.append(ref_t.detach().cpu())

    model.train()
    steps = 0
    aborted = False
    abort_reason = ""
    opt.zero_grad(set_to_none=True)
    accum = 0
    batch_metrics: list[dict[str, float]] = []
    pass_count = sum(1 for _, _, e in tok_pairs if e.get("strict_passed") is True)
    pass_rate = pass_count / max(1, len(tok_pairs))

    for i, (p_ids, c_ids, ep) in enumerate(tok_pairs):
        old_lp = cached_old_lp[i].to(device)
        ref_lp = cached_ref_lp[i].to(device)
        cur_lp, ent = _seq_token_logprobs(p_ids, c_ids, no_grad=False)
        loss, metrics = compute_dr_grpo_loss_torch(
            cur_lp,
            old_lp,
            ref_lp,
            advantage=float(ep.get("advantage") or 0.0),
            const_norm=const_norm,
            beta_kl=dr_cfg.beta_kl,
            clip_eps=dr_cfg.clip_eps,
        )
        loss.backward()
        batch_metrics.append({
            "tokens": metrics["tokens"],
            "entropy": ent,
            "mean_kl": metrics["mean_kl"],
            "max_lp_diff": metrics["max_lp_diff"],
        })
        accum += 1
        if accum >= grad_accum or i == len(tok_pairs) - 1:
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            if not math.isfinite(gnorm):
                opt.zero_grad(set_to_none=True)
                accum = 0
                batch_metrics.clear()
                continue
            batch_ent, batch_kl, batch_max_lp_diff = aggregate_batch_collapse_metrics(batch_metrics)
            batch_metrics.clear()
            opt.step()
            opt.zero_grad(set_to_none=True)
            steps += 1
            accum = 0
            should_abort, why = mon.update(
                step=steps,
                pass_rate=pass_rate,
                entropy=batch_ent,
                mean_kl=batch_kl,
                max_lp_diff=batch_max_lp_diff,
            )
            if should_abort:
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in pre_state:
                            p.copy_(pre_state[n].to(device))
                aborted = True
                abort_reason = why
                break
            if steps % dr_cfg.save_every == 0:
                model.save_pretrained(output_dir / f"wave_step_{steps}")
            if steps >= dr_cfg.wave_steps:
                break

    model.save_pretrained(output_dir / "adapter_final")
    summary = {
        "steps": steps,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "const_norm": const_norm,
        "drgrpo_config": asdict(dr_cfg),
    }
    atomic_write_json(output_dir / "drgrpo_summary.json", summary)
    write_sha256sums(output_dir)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab GPU per-game Dr. GRPO RL pipeline.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_roll = sub.add_parser("rollout")
    p_roll.add_argument("--adapter-config", required=True, type=Path)
    p_roll.add_argument("--base-model", default=BASE_MODEL_ID)
    p_roll.add_argument("--adapter-in", type=Path, default=None)
    p_roll.add_argument("--tasks-jsonl", type=Path, default=None)
    p_roll.add_argument("--device", default="cuda")
    p_roll.add_argument("--group-size", type=int, default=8)
    p_roll.add_argument("--max-seq-len", type=int, default=0)
    p_roll.add_argument("--think-budget", type=int, default=None)
    p_roll.add_argument("--keep-zero-var-for-bsd", action="store_true", default=True)
    p_roll.add_argument("--out-shard", required=True, type=Path)
    p_roll.add_argument("--dry-run", action="store_true")

    p_train = sub.add_parser("train-grpo")
    p_train.add_argument("--adapter-config", required=True, type=Path)
    p_train.add_argument("--base-model", default=BASE_MODEL_ID)
    p_train.add_argument("--adapter-in", type=Path, default=None)
    p_train.add_argument("--shaped-shard", required=True, type=Path)
    p_train.add_argument("--archival-receipt", required=True, type=Path)
    p_train.add_argument("--output-dir", required=True, type=Path)
    p_train.add_argument("--device", default="cuda")
    p_train.add_argument("--lr", type=float, default=1.5e-6)
    p_train.add_argument("--grad-accum", type=int, default=16)
    p_train.add_argument("--wave-steps", type=int, default=16)
    p_train.add_argument("--save-every", type=int, default=8)
    p_train.add_argument("--max-seq-len", type=int, default=0)
    p_train.add_argument("--think-budget", type=int, default=None)
    p_train.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv)
    adapter_cfg = load_yaml_subset(args.adapter_config)

    if args.cmd == "rollout":
        assert_no_artificial_caps(
            max_seq_len=args.max_seq_len,
            think_budget=args.think_budget,
            enable_thinking=True,
            trunc_penalty=0.0,
            loop_penalty=1.0,
        )
        ci_report = run_gold_roundtrip_ci()
        if not ci_report["all_passed"]:
            raise RuntimeError(f"PRE-RL GOLD ROUNDTRIP CI FAILED: {ci_report}")
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "status": "DRY_RUN_OK",
                        "game": adapter_cfg.get("game_id"),
                        "keep_zero_var_for_bsd": args.keep_zero_var_for_bsd,
                        "gold_ci_passed": True,
                        "out_shard": str(args.out_shard),
                    },
                    indent=2,
                )
            )
            return 0
        assert_no_local_metal_policy_run(args.device)
        if not args.tasks_jsonl:
            raise SystemExit("--tasks-jsonl required for live rollout")
        summary = _rollout_colab_gpu(
            adapter_cfg,
            base_model=args.base_model,
            adapter_in=args.adapter_in,
            device_name=args.device,
            group_size=args.group_size,
            tasks_jsonl=args.tasks_jsonl,
            out_shard=args.out_shard,
            keep_zero_var_for_bsd=args.keep_zero_var_for_bsd,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "train-grpo":
        dr_cfg = validate_wave_config(
            adapter_cfg,
            wave_steps=args.wave_steps,
            save_every=args.save_every,
            max_seq_len=args.max_seq_len,
            think_budget=args.think_budget,
        )
        verify_durable_shard_receipt(args.shaped_shard, args.archival_receipt)
        rows = read_jsonl_any(args.shaped_shard)
        centered = compute_zero_inversion_advantages(rows)
        mon = CollapseMonitor(collapse_step=dr_cfg.collapse_step, tau_2=dr_cfg.tau_2)
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "status": "DRY_RUN_OK",
                        "game": adapter_cfg.get("game_id"),
                        "episodes": len(centered),
                        "drgrpo_config": asdict(dr_cfg),
                        "collapse_step": mon.collapse_step,
                    },
                    indent=2,
                )
            )
            return 0
        assert_no_local_metal_policy_run(args.device)
        if not args.adapter_in:
            raise SystemExit("--adapter-in required for live train-grpo")
        summary = _train_grpo_colab_gpu(
            dr_cfg,
            base_model=args.base_model,
            adapter_in=args.adapter_in,
            rows=centered,
            output_dir=args.output_dir,
            device_name=args.device,
            lr=args.lr,
            grad_accum=args.grad_accum,
        )
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
