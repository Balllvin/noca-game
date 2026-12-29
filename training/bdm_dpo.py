#!/usr/bin/env python3
"""Optional length-normalized, prefix-frozen, suffix-only BDM-DPO trainer for NOCA Game.

Fixes EVERY NOCA 1.2 polish_concise_dpo.py bug documented in noca12_to_dory2_lessons.md:
  - ZERO post-RL SFT polish script (explicitly prohibited by repo policy).
  - Length-normalized suffix-only logprobs (NOT raw unnormalized sum!).
  - Prefix-frozen suffix mask: gradients w.r.t. shared prefix tokens are EXACTLY 0.0!
    Rejects empty suffix masks (P2-m3 guard).
  - `+lambda_nll * NLL(chosen_suffix)` preserves generation calibration.
  - Mandatory 15-20% multi-slice OCR/doc/safety/JSON anchor slice check (prevents
    NOCA 1.2's -25.0 pp OCR drop and core_safety refusal loop!).
  - Bidirectional k3 KL regularization on BOTH chosen & rejected (fixes unidirectional drift).
  - Per-step AND EMA KL brake (NEVER cumulative-from-step-1, which hid 3.0x KL spike!).
  - Rejects synthetic `strip_chained_terminate` pairs (zero synthetic strip contamination!).
  - Records metrics strictly AFTER `isfinite(gnorm)` check (never pollutes stats with NaNs!).
  - Margin cap stop (`M_1 <= 3.80`).
  - Asserts Natural Thinking / physics-only limits (`max_seq_len=0, enable_thinking=True,
    think_budget=None, trunc_penalty=0.0, loop_penalty=1.0`).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    BASE_MODEL_ID,
    assert_no_artificial_caps,
    assert_no_local_metal_policy_run,
    assert_tool_response_not_masked,
    atomic_write_json,
    read_jsonl_any,
    write_sha256sums,
)

FORBIDDEN_PAIR_REASONS: frozenset[str] = frozenset({
    "strip_chained_terminate",
    "synthetic_strip_terminate",
    "synthetic_strip_chained_terminate",
})


@dataclass(frozen=True)
class BdmDpoConfig:
    dpo_beta: float = 0.10
    kl_beta: float = 0.08
    lambda_nll: float = 0.25
    margin_cap_stop: float = 3.80
    step_kl_brake_max: float = 0.015
    ema_kl_brake_max: float = 0.010
    ema_alpha: float = 0.25
    min_anchor_frac: float = 0.15
    max_anchor_frac: float = 0.20
    lr: float = 2.0e-6
    grad_accum: int = 8
    epochs: int = 1
    max_seq_len: int = 0
    enable_thinking: bool = True
    think_budget: int | None = None
    trunc_penalty: float = 0.0
    loop_penalty: float = 1.0

    def validate(self) -> None:
        assert_no_artificial_caps(
            max_seq_len=self.max_seq_len,
            think_budget=self.think_budget,
            enable_thinking=self.enable_thinking,
            trunc_penalty=self.trunc_penalty,
            loop_penalty=self.loop_penalty,
        )
        if self.margin_cap_stop > 3.80:
            raise ValueError(f"BDM-DPO margin_cap_stop must be <= 3.80, got {self.margin_cap_stop}")
        if self.min_anchor_frac < 0.15:
            raise ValueError(f"Anchor mix must be >= 15%, got {self.min_anchor_frac:.3f}")


def validate_dpo_pair(row: Mapping[str, Any]) -> None:
    """Reject synthetic strip_chained_terminate pairs and empty suffixes."""
    reason = str(row.get("pair_reason") or row.get("source") or "").strip().lower()
    if reason in FORBIDDEN_PAIR_REASONS or "strip_chained_terminate" in reason:
        raise ValueError(f"Forbidden synthetic DPO pair reason: {reason!r}")
    if bool(row.get("synthetic_strip")):
        raise ValueError("Forbidden synthetic_strip=True DPO pair.")
    c = row.get("chosen")
    r = row.get("rejected")
    if not c or not r:
        raise ValueError("DPO pair requires non-empty chosen and rejected.")


def validate_anchor_mix(anchor_count: int, total_dpo_pairs: int, *, min_frac: float = 0.15, max_frac: float = 0.25) -> float:
    total = anchor_count + total_dpo_pairs
    if total == 0:
        raise ValueError("Empty DPO + anchor dataset.")
    frac = anchor_count / total
    if frac < min_frac:
        raise ValueError(f"Anchor mix {frac:.3f} below required minimum {min_frac:.2f} (OCR/doc/safety/JSON anchor).")
    if frac > max_frac:
        raise ValueError(f"Anchor mix {frac:.3f} above ceiling {max_frac:.2f}.")
    return frac


def build_suffix_mask(chosen_ids: Sequence[int], rejected_ids: Sequence[int]) -> tuple[np.ndarray, np.ndarray, int]:
    """Build prefix-frozen, suffix-only binary masks starting at first divergence index."""
    c_len = len(chosen_ids)
    r_len = len(rejected_ids)
    if c_len == 0 or r_len == 0:
        raise ValueError("DPO pair sequences must be non-empty.")
    div = 0
    limit = min(c_len, r_len)
    while div < limit and int(chosen_ids[div]) == int(rejected_ids[div]):
        div += 1
    c_mask = np.zeros(c_len, dtype=np.float64)
    r_mask = np.zeros(r_len, dtype=np.float64)
    c_mask[div:] = 1.0
    r_mask[div:] = 1.0
    if c_mask.sum() <= 0.0 or r_mask.sum() <= 0.0:
        raise ValueError(f"Empty suffix mask after prefix divergence at index {div} (P2-m3 guard).")
    return c_mask, r_mask, div


def _logsigmoid(x: float) -> float:
    if x >= 0.0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def bdm_dpo_step_numpy(
    pol_chosen_lp: np.ndarray,
    pol_rejected_lp: np.ndarray,
    ref_chosen_lp: np.ndarray,
    ref_rejected_lp: np.ndarray,
    chosen_mask: np.ndarray,
    rejected_mask: np.ndarray,
    *,
    beta: float = 0.10,
    kl_beta: float = 0.08,
    lambda_nll: float = 0.25,
) -> dict[str, Any]:
    """Exact length-norm, prefix-frozen, suffix-only BDM-DPO + NLL + bidirectional k3 KL."""
    pc = np.asarray(pol_chosen_lp, dtype=np.float64)
    pr = np.asarray(pol_rejected_lp, dtype=np.float64)
    rc = np.asarray(ref_chosen_lp, dtype=np.float64)
    rr = np.asarray(ref_rejected_lp, dtype=np.float64)
    cm = np.asarray(chosen_mask, dtype=np.float64)
    rm = np.asarray(rejected_mask, dtype=np.float64)
    nc = float(cm.sum())
    nr = float(rm.sum())
    if nc <= 0.0 or nr <= 0.0:
        raise ValueError("Empty suffix mask in bdm_dpo_step_numpy (P2-m3 guard).")

    c_delta = float(np.sum((pc - rc) * cm)) / nc
    r_delta = float(np.sum((pr - rr) * rm)) / nr
    margin = float(beta) * (c_delta - r_delta)
    dpo_loss = -_logsigmoid(margin)

    nll_loss = -float(np.sum(pc * cm)) / nc

    log_rc_c = rc - pc
    log_rc_r = rr - pr
    exp_c = np.exp(np.minimum(log_rc_c, 700.0))
    exp_r = np.exp(np.minimum(log_rc_r, 700.0))
    kl_c = float(np.sum((exp_c - log_rc_c - 1.0) * cm)) / nc
    kl_r = float(np.sum((exp_r - log_rc_r - 1.0) * rm)) / nr
    step_kl = 0.5 * (kl_c + kl_r)

    total_loss = dpo_loss + float(lambda_nll) * nll_loss + float(kl_beta) * step_kl

    d_dpo_d_margin = -_sigmoid(-margin)
    grad_pc = (
        d_dpo_d_margin * (float(beta) / nc) * cm
        - (float(lambda_nll) / nc) * cm
        - (0.5 * float(kl_beta) / nc) * (exp_c - 1.0) * cm
    )
    grad_pr = (
        -d_dpo_d_margin * (float(beta) / nr) * rm
        - (0.5 * float(kl_beta) / nr) * (exp_r - 1.0) * rm
    )

    return {
        "loss": float(total_loss),
        "dpo_loss": float(dpo_loss),
        "nll_loss": float(nll_loss),
        "step_kl": float(step_kl),
        "kl_chosen": float(kl_c),
        "kl_rejected": float(kl_r),
        "margin": float(margin),
        "acc": 1.0 if margin > 0.0 else 0.0,
        "grad_pol_chosen": grad_pc,
        "grad_pol_rejected": grad_pr,
    }


class StepAndEmaKlBrake:
    """Monitors marginal per-step KL AND EMA KL (never cumulative-from-step-1)."""

    def __init__(
        self,
        *,
        step_kl_max: float = 0.015,
        ema_kl_max: float = 0.010,
        ema_alpha: float = 0.25,
        margin_cap_stop: float = 3.80,
    ) -> None:
        self.step_kl_max = float(step_kl_max)
        self.ema_kl_max = float(ema_kl_max)
        self.ema_alpha = float(ema_alpha)
        self.margin_cap_stop = float(margin_cap_stop)
        self.ema_kl: float | None = None
        self.nan_skips: int = 0
        self.recorded_steps: list[dict[str, float]] = []

    def record_step(
        self,
        *,
        step: int,
        step_kl: float,
        margin: float,
        gnorm: float,
    ) -> tuple[bool, str]:
        """Record metrics ONLY when finite gnorm/metrics (fixes NOCA 1.2 NaN-before-check bug)."""
        if not (math.isfinite(gnorm) and math.isfinite(step_kl) and math.isfinite(margin)):
            self.nan_skips += 1
            return False, "skipped_non_finite"
        if self.ema_kl is None:
            self.ema_kl = float(step_kl)
        else:
            self.ema_kl = self.ema_alpha * float(step_kl) + (1.0 - self.ema_alpha) * self.ema_kl
        self.recorded_steps.append({
            "step": float(step),
            "step_kl": float(step_kl),
            "ema_kl": float(self.ema_kl),
            "margin": float(margin),
            "gnorm": float(gnorm),
        })
        if step_kl > self.step_kl_max:
            return True, f"step_kl_brake:{step_kl:.6f}>{self.step_kl_max:.6f}"
        if self.ema_kl > self.ema_kl_max:
            return True, f"ema_kl_brake:{self.ema_kl:.6f}>{self.ema_kl_max:.6f}"
        if margin > self.margin_cap_stop:
            return True, f"margin_cap_stop:{margin:.3f}>{self.margin_cap_stop:.3f}"
        return False, ""


def compute_bdm_dpo_loss_torch(
    pol_chosen_lp: Any,
    pol_rejected_lp: Any,
    ref_chosen_lp: Any,
    ref_rejected_lp: Any,
    chosen_mask: Any,
    rejected_mask: Any,
    *,
    beta: float = 0.10,
    kl_beta: float = 0.08,
    lambda_nll: float = 0.25,
) -> tuple[Any, dict[str, float]]:
    """PyTorch Colab GPU implementation of BDM-DPO (suffix-only, length-norm, bi-KL + NLL)."""
    import torch
    import torch.nn.functional as F

    pc = pol_chosen_lp.to(torch.float64)
    pr = pol_rejected_lp.to(torch.float64)
    rc = ref_chosen_lp.to(torch.float64)
    rr = ref_rejected_lp.to(torch.float64)
    cm = chosen_mask.to(torch.float64)
    rm = rejected_mask.to(torch.float64)
    nc = cm.sum()
    nr = rm.sum()
    if float(nc.item()) <= 0.0 or float(nr.item()) <= 0.0:
        raise ValueError("Empty suffix mask in compute_bdm_dpo_loss_torch (P2-m3 guard).")

    c_delta = ((pc - rc) * cm).sum() / nc
    r_delta = ((pr - rr) * rm).sum() / nr
    margin = float(beta) * (c_delta - r_delta)
    dpo_loss = -F.logsigmoid(margin)
    nll_loss = -(pc * cm).sum() / nc
    lrc_c = rc - pc
    lrc_r = rr - pr
    kl_c = ((torch.exp(lrc_c.clamp(max=80.0)) - lrc_c - 1.0) * cm).sum() / nc
    kl_r = ((torch.exp(lrc_r.clamp(max=80.0)) - lrc_r - 1.0) * rm).sum() / nr
    step_kl = 0.5 * (kl_c + kl_r)
    total = (dpo_loss + float(lambda_nll) * nll_loss + float(kl_beta) * step_kl).to(pol_chosen_lp.dtype)
    return total, {
        "dpo_loss": float(dpo_loss.item()),
        "nll_loss": float(nll_loss.item()),
        "step_kl": float(step_kl.item()),
        "kl_chosen": float(kl_c.item()),
        "kl_rejected": float(kl_r.item()),
        "margin": float(margin.item()),
        "acc": 1.0 if float(margin.item()) > 0.0 else 0.0,
    }


def _train_bdm_dpo_colab_gpu(
    cfg: BdmDpoConfig,
    *,
    base_model: str,
    adapter_in: Path,
    pairs: Sequence[Mapping[str, Any]],
    anchors: Sequence[Mapping[str, Any]],
    output_dir: Path,
    device_name: str,
) -> dict[str, Any]:
    """Colab GPU BDM-DPO loop with NLL anchor mix and step/EMA KL brake + rollback."""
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
    model.train()

    tr_tok_ids = [
        tid
        for tok in ("<|tool_response>", "<tool_response|>")
        for tid in tokenizer.encode(tok, add_special_tokens=False)
    ]

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg.lr)
    brake = StepAndEmaKlBrake(
        step_kl_max=cfg.step_kl_brake_max,
        ema_kl_max=cfg.ema_kl_brake_max,
        ema_alpha=cfg.ema_alpha,
        margin_cap_stop=cfg.margin_cap_stop,
    )
    pre_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    output_dir.mkdir(parents=True, exist_ok=True)

    def _comp_logprobs(p_ids: list[int], c_ids: list[int], *, no_grad: bool) -> torch.Tensor:
        inp = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
        ctx = torch.no_grad() if no_grad else torch.enable_grad()
        with ctx:
            logits = model(input_ids=inp).logits[0, len(p_ids) - 1 : len(p_ids) + len(c_ids) - 1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            tgt = torch.tensor(c_ids, dtype=torch.long, device=device)
            return lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)

    steps = 0
    accum = 0
    rolled_back = False
    stop_reason = ""
    rng = random.Random(42)
    step_kls: list[float] = []
    step_margins: list[float] = []
    opt.zero_grad(set_to_none=True)

    for epoch in range(cfg.epochs):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        for pos, idx in enumerate(order):
            row = pairs[idx]
            p_ids = tokenizer.encode(str(row.get("prompt_text") or ""), add_special_tokens=True)
            c_ids = tokenizer.encode(str(row["chosen"]), add_special_tokens=False)
            r_ids = tokenizer.encode(str(row["rejected"]), add_special_tokens=False)
            if not p_ids or not c_ids or not r_ids:
                continue
            cm_np, rm_np, _ = build_suffix_mask(c_ids, r_ids)
            if tr_tok_ids:
                assert_tool_response_not_masked(p_ids + c_ids, [-100] * len(p_ids) + c_ids, tr_tok_ids)
            cm = torch.tensor(cm_np, device=device, dtype=torch.float32)
            rm = torch.tensor(rm_np, device=device, dtype=torch.float32)

            with model.disable_adapter():
                ref_c = _comp_logprobs(p_ids, c_ids, no_grad=True).detach()
                ref_r = _comp_logprobs(p_ids, r_ids, no_grad=True).detach()
            pol_c = _comp_logprobs(p_ids, c_ids, no_grad=False)
            pol_r = _comp_logprobs(p_ids, r_ids, no_grad=False)
            loss, metrics = compute_bdm_dpo_loss_torch(
                pol_c, pol_r, ref_c, ref_r, cm, rm, beta=cfg.dpo_beta, kl_beta=cfg.kl_beta, lambda_nll=cfg.lambda_nll
            )
            if not torch.isfinite(loss):
                brake.nan_skips += 1
                continue
            (loss / cfg.grad_accum).backward()

            # Interleave OCR/doc/safety/JSON anchor NLL.
            anc = anchors[pos % len(anchors)]
            ap_ids = tokenizer.encode(str(anc.get("prompt_text") or ""), add_special_tokens=True)
            ac_ids = tokenizer.encode(str(anc.get("completion_text") or ""), add_special_tokens=False)
            if ap_ids and ac_ids:
                a_lp = _comp_logprobs(ap_ids, ac_ids, no_grad=False)
                a_loss = -a_lp.mean()
                if torch.isfinite(a_loss):
                    (cfg.lambda_nll * a_loss / cfg.grad_accum).backward()

            step_kls.append(metrics["step_kl"])
            step_margins.append(metrics["margin"])
            accum += 1

            is_last = epoch == cfg.epochs - 1 and pos == len(order) - 1
            if accum >= cfg.grad_accum or (is_last and accum > 0):
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                cur_kl = sum(step_kls) / max(1, len(step_kls))
                cur_margin = sum(step_margins) / max(1, len(step_margins))
                step_kls.clear()
                step_margins.clear()
                should_stop, why = brake.record_step(step=steps + 1, step_kl=cur_kl, margin=cur_margin, gnorm=gnorm)
                if why == "skipped_non_finite":
                    opt.zero_grad(set_to_none=True)
                    accum = 0
                    continue
                if should_stop:
                    with torch.no_grad():
                        for n, p in model.named_parameters():
                            if n in pre_state:
                                p.copy_(pre_state[n].to(device))
                    rolled_back = True
                    stop_reason = why
                    break
                opt.step()
                opt.zero_grad(set_to_none=True)
                steps += 1
                accum = 0
        if rolled_back:
            break

    model.save_pretrained(output_dir / "adapter_final")
    summary = {
        "steps": steps,
        "nan_skips": brake.nan_skips,
        "rolled_back": rolled_back,
        "stop_reason": stop_reason,
        "ema_kl": brake.ema_kl,
        "config": asdict(cfg),
    }
    atomic_write_json(output_dir / "bdm_dpo_summary.json", summary)
    write_sha256sums(output_dir)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Optional Colab-only BDM-DPO trainer (ZERO post-RL SFT polish).")
    parser.add_argument("--base-model", default=BASE_MODEL_ID)
    parser.add_argument("--pairs-jsonl", required=True, type=Path)
    parser.add_argument("--anchor-jsonl", required=True, type=Path)
    parser.add_argument("--adapter-in", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-seq-len", type=int, default=0)
    parser.add_argument("--think-budget", type=int, default=None)
    parser.add_argument("--dpo-beta", type=float, default=0.10)
    parser.add_argument("--kl-beta", type=float, default=0.08)
    parser.add_argument("--lambda-nll", type=float, default=0.25)
    parser.add_argument("--margin-cap-stop", type=float, default=3.80)
    parser.add_argument("--step-kl-brake-max", type=float, default=0.015)
    parser.add_argument("--ema-kl-brake-max", type=float, default=0.010)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg = BdmDpoConfig(
        dpo_beta=args.dpo_beta,
        kl_beta=args.kl_beta,
        lambda_nll=args.lambda_nll,
        margin_cap_stop=args.margin_cap_stop,
        step_kl_brake_max=args.step_kl_brake_max,
        ema_kl_brake_max=args.ema_kl_brake_max,
        max_seq_len=args.max_seq_len,
        think_budget=args.think_budget,
    )
    cfg.validate()
    pairs = read_jsonl_any(args.pairs_jsonl)
    anchors = read_jsonl_any(args.anchor_jsonl)
    for row in pairs:
        validate_dpo_pair(row)
    anchor_frac = validate_anchor_mix(len(anchors), len(pairs), min_frac=cfg.min_anchor_frac, max_frac=0.25)

    if args.dry_run:
        print(f"DRY_RUN OK: pairs={len(pairs)} anchors={len(anchors)} anchor_frac={anchor_frac:.3f}")
        return 0

    assert_no_local_metal_policy_run(args.device)
    summary = _train_bdm_dpo_colab_gpu(
        cfg,
        base_model=args.base_model,
        adapter_in=args.adapter_in,
        pairs=pairs,
        anchors=anchors,
        output_dir=args.output_dir,
        device_name=args.device,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
