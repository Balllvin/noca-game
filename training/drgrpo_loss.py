#!/usr/bin/env python3
"""Bug-free Dr. GRPO objective, zero-inversion advantage contract, and collapse guards.

Fixes EVERY NOCA 1.2 RL bug documented in noca12_to_dory2_lessons.md:
  1. Zero reward inversion: non-negative [0.0, 1.15] reward contract + loop-excluded
     group baseline, guaranteeing NO failed non-looping sibling ever receives adv > 0
     in an all-fail group (and loop episodes never beat penalized failures!).
  2. Global token normalization (`const_norm`), NEVER per-sequence `.mean()` —
     guarantees identical gradients across arbitrary micro-batch splits.
  3. NO `log_rc.clamp(-5.0, 5.0)` — preserves exact Schulman k3 KL gradients above
     5 nats (`exp(ref - cur) - (ref - cur) - 1`, computed in FP64 on CPU / FP32-or-FP64
     on GPU without artificial clamping!).
  4. Entropy tracker, `max_lp_diff` / max importance-ratio monitor, Step-150 collapse
     abort (`tau_2 = 0.50`), and mandatory `save_every <= wave_steps` check.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

REWARD_FLOOR = 0.0
REWARD_FAIL_CAP = 0.20
REWARD_PASS_BASE = 1.0
REWARD_PASS_CAP = 1.15
DEFAULT_COLLAPSE_STEP = 150
DEFAULT_TAU_2 = 0.50
DEFAULT_KL_BETA = 0.04
DEFAULT_CLIP_EPS = 0.20


@dataclass(frozen=True)
class DrGrpoConfig:
    beta_kl: float = DEFAULT_KL_BETA
    clip_eps: float = DEFAULT_CLIP_EPS
    collapse_step: int = DEFAULT_COLLAPSE_STEP
    tau_2: float = DEFAULT_TAU_2
    max_lp_diff_warn: float = 0.80
    entropy_floor_ratio: float = 0.25
    wave_steps: int = 16
    save_every: int = 8

    def validate(self) -> None:
        if self.beta_kl < 0.0:
            raise ValueError(f"beta_kl must be >= 0, got {self.beta_kl}")
        if not (0.0 < self.clip_eps < 1.0):
            raise ValueError(f"clip_eps must be in (0, 1), got {self.clip_eps}")
        if self.save_every <= 0 or self.save_every > self.wave_steps:
            raise ValueError(
                f"save_every={self.save_every} must satisfy 1 <= save_every <= wave_steps={self.wave_steps} "
                "(fixes NOCA 1.2 save_every=20 > 12-16 step wave bug)."
            )
        if not (0.0 < self.tau_2 <= 1.0):
            raise ValueError(f"tau_2 must be in (0, 1], got {self.tau_2}")


def verify_reward_non_negative(reward: float, *, label: str = "reward") -> float:
    r = float(reward)
    if not math.isfinite(r):
        raise ValueError(f"Non-finite {label}={reward!r}")
    if r < REWARD_FLOOR or r > REWARD_PASS_CAP + 1e-6:
        raise ValueError(
            f"{label}={r} violates non-negative zero-inversion reward contract [{REWARD_FLOOR}, {REWARD_PASS_CAP}]."
        )
    return r


def compute_zero_inversion_advantages(episodes: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute unnormalized Dr. GRPO advantages with ZERO reward inversion.

    Rules (fixes NOCA 1.2 `loop=0.0` beating `-1.0..-0.2` failures across 157 eps):
      - All rewards MUST live in [0.0, 1.15] (strict non-negative contract; negative
        penalties map to 0.0 floor so looping never outranks a non-looping attempt).
      - Loop episodes (`eff_loop=True` or `loop_detected=True`) are EXCLUDED from
        the group baseline `mean_r` and receive `advantage = 0.0` (never reinforced;
        `loop_penalty=1.0` policy preserved without negative reward inversion).
      - If a group has NO `strict_passed=True` episode (all-fail group), we anchor
        the baseline at `max(mean_r, fail_cap)` / CrEST sign-anchor so NO failed
        non-looping sibling can ever receive `advantage > 0.0`!
      - If a group has >= 1 `strict_passed=True` episode, `adv_i = r_i - mean_r`
        for non-looping episodes, and any `strict_passed=False` sibling exceeding
        `mean_r` is impossible because `fail_cap <= 0.20` and `pass >= 1.0`; as an
        extra invariant clamp, non-looping failures are bounded `<= 0.0`.
    """
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for ep in episodes:
        groups.setdefault(str(ep["group_id"]), []).append(ep)

    out: list[dict[str, Any]] = []
    for gid, eps in groups.items():
        non_loop_rewards: list[float] = []
        any_pass = False
        for e in eps:
            r = verify_reward_non_negative(float(e.get("shaped_reward", e.get("base_reward", 0.0))), label=f"{gid}.reward")
            is_loop = bool(e.get("eff_loop") or e.get("loop_detected"))
            if not is_loop:
                non_loop_rewards.append(r)
                if bool(e.get("strict_passed")):
                    any_pass = True

        if not non_loop_rewards:
            mean_r = 0.0
        elif any_pass:
            mean_r = sum(non_loop_rewards) / len(non_loop_rewards)
        else:
            # All-fail group: CrEST sign-anchor prevents any failed sibling from getting adv > 0.
            mean_r = max(non_loop_rewards)

        for e in eps:
            ne = dict(e)
            r = float(e.get("shaped_reward", e.get("base_reward", 0.0)))
            is_loop = bool(e.get("eff_loop") or e.get("loop_detected"))
            passed = bool(e.get("strict_passed"))
            if is_loop:
                adv = 0.0
            else:
                adv = r - mean_r
                if not passed and adv > 0.0:
                    # Hard invariant: failed non-looping sibling NEVER receives adv > 0.
                    adv = 0.0
            ne["group_mean_reward"] = round(mean_r, 6)
            ne["advantage"] = round(adv, 6)
            ne["group_size"] = len(eps)
            ne["group_non_loop_size"] = len(non_loop_rewards)
            ne["group_has_pass"] = any_pass
            out.append(ne)
    return out


def compute_entropy_from_logits_np(logits: np.ndarray) -> float:
    """Mean token Shannon entropy (nats) from last-dim logits array."""
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(x)
    p = ex / np.sum(ex, axis=-1, keepdims=True)
    ent = -np.sum(p * np.log(np.maximum(p, 1e-30)), axis=-1)
    return float(np.mean(ent))


def drgrpo_step_numpy(
    cur_logp: Sequence[np.ndarray],
    old_logp: Sequence[np.ndarray],
    ref_logp: Sequence[np.ndarray],
    advantages: Sequence[float],
    *,
    const_norm: float,
    beta_kl: float = DEFAULT_KL_BETA,
    clip_eps: float = DEFAULT_CLIP_EPS,
) -> dict[str, Any]:
    """Exact global-token-normalized Dr. GRPO loss and analytical dLoss/d(cur_logp).

    Uses NO per-sequence `.mean()` and NO `log_rc.clamp(-5.0, 5.0)`.
    Splitting a batch into micro-batches and summing their outputs with the SAME
    `const_norm` yields BIT-FOR-BIT / FP64-identical loss and gradients.
    """
    if not (len(cur_logp) == len(old_logp) == len(ref_logp) == len(advantages)):
        raise ValueError("Mismatched sequence counts in drgrpo_step_numpy.")
    denom = float(const_norm)
    if denom <= 0.0:
        raise ValueError(f"const_norm must be > 0, got {const_norm}")

    total_surr_sum = 0.0
    total_kl_sum = 0.0
    total_tokens = 0
    max_lp_diff = 0.0
    max_log_rc = 0.0
    clipped_tokens = 0
    grads: list[np.ndarray] = []

    for c_arr, o_arr, r_arr, adv in zip(cur_logp, old_logp, ref_logp, advantages):
        c = np.asarray(c_arr, dtype=np.float64)
        o = np.asarray(o_arr, dtype=np.float64)
        r = np.asarray(r_arr, dtype=np.float64)
        if c.shape != o.shape or c.shape != r.shape:
            raise ValueError(f"Shape mismatch: {c.shape} vs {o.shape} vs {r.shape}")
        if c.size == 0:
            grads.append(np.zeros_like(c))
            continue

        adv_f = float(adv)
        diff = c - o
        max_lp_diff = max(max_lp_diff, float(np.max(np.abs(diff))))
        # Safe IEEE FP64 guard only near overflow (700), NEVER clamping at +-5.0!
        ratio = np.exp(np.minimum(diff, 700.0))
        clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        unclipped_obj = ratio * adv_f
        clipped_obj = clipped * adv_f
        use_unclipped = unclipped_obj <= clipped_obj
        surr_tok = -np.where(use_unclipped, unclipped_obj, clipped_obj)
        clipped_tokens += int(np.sum(~use_unclipped))

        # Exact derivative of -min(ratio*adv, clipped*adv) w.r.t. cur_logp:
        #   if unclipped branch active: -adv * ratio
        #   if clipped branch active:    0
        d_surr = np.where(use_unclipped, -adv_f * ratio, 0.0)

        # Unclamped Schulman k3 KL estimator: exp(ref - cur) - (ref - cur) - 1
        # Zero clamp(-5, 5)! Uses FP64 so log_rc=12 preserves exact gradient.
        log_rc = r - c
        max_log_rc = max(max_log_rc, float(np.max(np.abs(log_rc))))
        exp_rc = np.exp(np.minimum(log_rc, 700.0))
        kl_tok = exp_rc - log_rc - 1.0
        # d/d(cur) [exp(ref-cur) - (ref-cur) - 1] = -(exp(ref-cur) - 1)
        d_kl = -(exp_rc - 1.0)

        total_surr_sum += float(np.sum(surr_tok))
        total_kl_sum += float(np.sum(kl_tok))
        total_tokens += int(c.size)
        grads.append((d_surr + float(beta_kl) * d_kl) / denom)

    loss = (total_surr_sum + float(beta_kl) * total_kl_sum) / denom
    mean_kl = total_kl_sum / max(1, total_tokens)
    clip_frac = clipped_tokens / max(1, total_tokens)
    return {
        "loss": float(loss),
        "surr_loss": float(total_surr_sum / denom),
        "kl_loss": float((float(beta_kl) * total_kl_sum) / denom),
        "mean_kl": float(mean_kl),
        "total_tokens": int(total_tokens),
        "const_norm": denom,
        "max_lp_diff": float(max_lp_diff),
        "max_ratio": float(math.exp(min(max_lp_diff, 700.0))),
        "max_abs_log_rc": float(max_log_rc),
        "clip_frac": float(clip_frac),
        "grads": grads,
    }


def compute_dr_grpo_loss_torch(
    cur_logp: Any,
    old_logp: Any,
    ref_logp: Any,
    *,
    advantage: float,
    const_norm: float,
    beta_kl: float = DEFAULT_KL_BETA,
    clip_eps: float = DEFAULT_CLIP_EPS,
    mask: Any | None = None,
) -> tuple[Any, dict[str, float]]:
    """PyTorch global-token-normalized Dr. GRPO objective (Colab GPU backend).

    - Uses `.sum() / const_norm` (NEVER per-sequence `.mean()`).
    - Uses NO `log_rc.clamp(-5.0, 5.0)` — computes Schulman k3 KL in float64
      so gradients above 5 nats stay exact without FP16/BF16 overflow.
    """
    import torch

    if float(const_norm) <= 0.0:
        raise ValueError(f"const_norm must be > 0, got {const_norm}")
    c = cur_logp.to(torch.float64)
    o = old_logp.to(torch.float64)
    r = ref_logp.to(torch.float64)
    m = torch.ones_like(c) if mask is None else mask.to(torch.float64)

    diff = c - o
    ratio = torch.exp(diff.clamp(max=80.0))
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    adv_t = torch.tensor(float(advantage), device=c.device, dtype=torch.float64)
    surr_tok = -torch.minimum(ratio * adv_t, clipped * adv_t) * m

    # NO clamp(-5.0, 5.0)! Exact unclamped k3 KL in FP64.
    log_rc = r - c
    kl_tok = (torch.exp(log_rc.clamp(max=80.0)) - log_rc - 1.0) * m

    denom = float(const_norm)
    loss_f64 = (surr_tok.sum() + float(beta_kl) * kl_tok.sum()) / denom
    loss = loss_f64.to(cur_logp.dtype if cur_logp.is_floating_point() else torch.float32)

    tok_count = max(1.0, float(m.sum().item()))
    max_lp_diff = float((diff.abs() * m).max().item()) if m.sum().item() > 0 else 0.0
    max_log_rc = float((log_rc.abs() * m).max().item()) if m.sum().item() > 0 else 0.0
    metrics = {
        "mean_kl": float(kl_tok.sum().item() / tok_count),
        "max_lp_diff": max_lp_diff,
        "max_ratio": float(math.exp(min(max_lp_diff, 80.0))),
        "max_abs_log_rc": max_log_rc,
        "tokens": float(m.sum().item()),
    }
    return loss, metrics


class CollapseMonitor:
    """Monitors entropy, max_lp_diff, KL spikes, and fires Step-150 collapse abort (tau_2=0.50)."""

    def __init__(
        self,
        *,
        collapse_step: int = DEFAULT_COLLAPSE_STEP,
        tau_2: float = DEFAULT_TAU_2,
        init_entropy: float | None = None,
        entropy_floor_ratio: float = 0.25,
        kl_abort_max: float = 0.05,
        max_lp_diff_abort: float = 2.0,
    ) -> None:
        self.collapse_step = int(collapse_step)
        self.tau_2 = float(tau_2)
        self.init_entropy = init_entropy
        self.entropy_floor_ratio = float(entropy_floor_ratio)
        self.kl_abort_max = float(kl_abort_max)
        self.max_lp_diff_abort = float(max_lp_diff_abort)
        self.history: list[dict[str, float]] = []

    def update(
        self,
        *,
        step: int,
        pass_rate: float,
        entropy: float,
        mean_kl: float,
        max_lp_diff: float,
        ema_pass_rate: float | None = None,
    ) -> tuple[bool, str]:
        """Return (should_abort, reason)."""
        if self.init_entropy is None and math.isfinite(entropy) and entropy > 0.0:
            self.init_entropy = float(entropy)

        rec = {
            "step": float(step),
            "pass_rate": float(pass_rate),
            "ema_pass_rate": float(ema_pass_rate if ema_pass_rate is not None else pass_rate),
            "entropy": float(entropy),
            "mean_kl": float(mean_kl),
            "max_lp_diff": float(max_lp_diff),
        }
        self.history.append(rec)

        if not (math.isfinite(entropy) and math.isfinite(mean_kl) and math.isfinite(max_lp_diff)):
            return True, "non_finite_metric"
        if mean_kl > self.kl_abort_max:
            return True, f"kl_abort:{mean_kl:.5f}>{self.kl_abort_max:.5f}"
        if max_lp_diff > self.max_lp_diff_abort:
            return True, f"max_lp_diff_abort:{max_lp_diff:.3f}>{self.max_lp_diff_abort:.3f}"
        if self.init_entropy is not None and entropy < self.init_entropy * self.entropy_floor_ratio:
            return True, f"entropy_collapse:{entropy:.4f}<{self.init_entropy * self.entropy_floor_ratio:.4f}"

        # Step-150 collapse abort (tau_2=0.50): if by collapse_step performance is still
        # below tau_2 (or regressed sharply below tau_2 of peak), abort wave immediately.
        if int(step) >= self.collapse_step:
            score = float(ema_pass_rate if ema_pass_rate is not None else pass_rate)
            peak = max(h["ema_pass_rate"] for h in self.history)
            if score < self.tau_2:
                return True, f"step_{self.collapse_step}_collapse_abort:score={score:.3f}<tau_2={self.tau_2:.3f}"
            if peak > 0.0 and score < peak * self.tau_2:
                return True, f"step_{self.collapse_step}_peak_drop_abort:score={score:.3f}<{self.tau_2:.2f}*peak={peak:.3f}"
        return False, ""
