#!/usr/bin/env python3
"""Colab-only Stage 1 Base Gaming Trunk SFT trainer from google/gemma-4-E2B-it.

Key invariants:
  - Starts fresh from google/gemma-4-E2B-it (NEVER noca12_polish_dpo!).
  - Physics-only limits: max_seq_len=0 (auto via compute_physical_context_limit),
    enable_thinking=True, think_budget=None, trunc_penalty=0.0, loop_penalty=1.0.
  - ZERO -100 masking on `<|tool_response>` tokens (`assert_tool_response_not_masked`).
  - Hardware ladder: A100 (BF16) -> L4 (BF16 + 8-bit Adam) -> T4 (4-bit + FP16).
  - ZERO local Mac Metal policy training (`assert_no_local_metal_policy_run`).
  - Requires pre-curated + decontaminated manifest (`anchor_frac` in [0.15, 0.25]).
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    BASE_MODEL_ID,
    assert_no_artificial_caps,
    assert_no_local_metal_policy_run,
    assert_tool_response_not_masked,
    atomic_write_json,
    compute_physical_context_limit,
    read_jsonl_any,
    write_sha256sums,
)


@dataclass(frozen=True)
class SftStage1Config:
    base_model: str = BASE_MODEL_ID
    lora_r: int = 32
    lora_alpha: float = 64.0
    lora_dropout: float = 0.0
    lr: float = 1.0e-4
    grad_accum: int = 16
    epochs: int = 1
    save_every: int = 100
    max_seq_len: int = 0
    enable_thinking: bool = True
    think_budget: int | None = None
    trunc_penalty: float = 0.0
    loop_penalty: float = 1.0
    min_anchor_frac: float = 0.15
    max_anchor_frac: float = 0.25
    freeze_vision: bool = True
    freeze_audio: bool = True
    use_int8_kv_ste: bool = True

    def validate(self) -> None:
        if "noca12_polish_dpo" in self.base_model.lower():
            raise ValueError("Do NOT train Stage 1 from noca12_polish_dpo; start fresh from google/gemma-4-E2B-it.")
        assert_no_artificial_caps(
            max_seq_len=self.max_seq_len,
            think_budget=self.think_budget,
            enable_thinking=self.enable_thinking,
            trunc_penalty=self.trunc_penalty,
            loop_penalty=self.loop_penalty,
        )
        if not (0.15 <= self.min_anchor_frac <= self.max_anchor_frac <= 0.30):
            raise ValueError("General/OCR/doc/safety anchor mix must stay in 15-25% band.")


def verify_stage1_manifest(manifest_path: Path, *, cfg: SftStage1Config) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    anchor_frac = float(manifest.get("anchor_frac") or 0.0)
    if anchor_frac < cfg.min_anchor_frac or anchor_frac > cfg.max_anchor_frac:
        raise ValueError(
            f"Stage 1 anchor_frac={anchor_frac:.3f} outside [{cfg.min_anchor_frac:.2f}, {cfg.max_anchor_frac:.2f}] "
            "(prevents NOCA 1.2's -58.6 pp reasoning forgetting!)."
        )
    if not manifest.get("decontam_clean"):
        raise ValueError("Stage 1 manifest must have decontam_clean=True.")
    if not manifest.get("bsd12_curated"):
        raise ValueError("Stage 1 manifest must have real bsd12_curated=True (post-BS-D run).")
    return manifest


def verify_dataset_no_tool_response_mask(
    rows: Sequence[Mapping[str, Any]],
    *,
    tool_response_token_ids: Sequence[int] = (99001, 99002),
) -> int:
    """Validate pre-tokenized samples never mask <|tool_response> tokens to -100."""
    checked = 0
    for row in rows:
        if "input_ids" in row and "labels" in row:
            assert_tool_response_not_masked(row["input_ids"], row["labels"], tool_response_token_ids)
            checked += 1
    return checked


def _select_colab_tier(gpu_name: str, vram_gib: float) -> dict[str, Any]:
    g = gpu_name.lower()
    if "a100" in g or "h100" in g or vram_gib >= 32.0:
        return {"tier": "a100", "dtype": "bf16", "load_in_4bit": False, "use_scaler": False, "use_8bit_adam": False}
    if "l4" in g or vram_gib >= 19.0:
        return {"tier": "l4", "dtype": "bf16", "load_in_4bit": False, "use_scaler": False, "use_8bit_adam": True}
    return {"tier": "t4", "dtype": "fp16", "load_in_4bit": True, "use_scaler": True, "use_8bit_adam": True}


def _train_colab_gpu(
    cfg: SftStage1Config,
    rows: Sequence[Mapping[str, Any]],
    output_dir: Path,
    device_name: str,
) -> dict[str, Any]:
    """Full PyTorch Colab GPU Stage 1 LoRA SFT loop (A100/L4/T4)."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig

    device = torch.device(device_name)
    if device.type != "cuda":
        raise RuntimeError(f"Expected Colab CUDA device, got {device_name!r}.")

    gpu_name = torch.cuda.get_device_name(device)
    free_b, total_b = torch.cuda.mem_get_info(device)
    tier = _select_colab_tier(gpu_name, total_b / (1024**3))
    amp_dtype = torch.bfloat16 if tier["dtype"] == "bf16" else torch.float16

    load_kwargs: dict[str, Any] = {"torch_dtype": amp_dtype, "device_map": {"": device}}
    if tier["load_in_4bit"]:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=amp_dtype,
        )

    processor = AutoProcessor.from_pretrained(cfg.base_model)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **load_kwargs)
    model_cfg = model.config.to_dict() if hasattr(model.config, "to_dict") else {}
    phys_ctx = compute_physical_context_limit(model_cfg, free_b, kv_quant="bf16")

    if cfg.freeze_vision or cfg.freeze_audio:
        for name, param in model.named_parameters():
            if (cfg.freeze_vision and "vision" in name.lower()) or (cfg.freeze_audio and "audio" in name.lower()):
                param.requires_grad = False

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    tr_tok_ids = [
        tid
        for tok in ("<|tool_response>", "<tool_response|>")
        for tid in tokenizer.encode(tok, add_special_tokens=False)
    ]

    trainable = [p for p in model.parameters() if p.requires_grad]
    if tier["use_8bit_adam"]:
        import bitsandbytes as bnb  # type: ignore

        opt = bnb.optim.AdamW8bit(trainable, lr=cfg.lr)
    else:
        opt = torch.optim.AdamW(trainable, lr=cfg.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=tier["use_scaler"])

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    steps = 0
    accum = 0
    nan_skips = 0
    losses: list[float] = []

    for epoch in range(cfg.epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for pos, idx in enumerate(order):
            row = rows[idx]
            if "input_ids" in row and "labels" in row:
                ids_list = list(row["input_ids"])
                lbl_list = list(row["labels"])
            else:
                prompt_text = str(row.get("prompt_text") or "")
                comp_text = str(row.get("completion_text") or "")
                p_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
                c_ids = tokenizer.encode(comp_text, add_special_tokens=False)
                ids_list = p_ids + c_ids
                lbl_list = [-100] * len(p_ids) + c_ids
            if len(ids_list) > phys_ctx or len(ids_list) < 2:
                continue
            if tr_tok_ids:
                assert_tool_response_not_masked(ids_list, lbl_list, tr_tok_ids)

            inp = torch.tensor([ids_list], dtype=torch.long, device=device)
            lbl = torch.tensor([lbl_list], dtype=torch.long, device=device)
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(input_ids=inp)
                shift_logits = out.logits[:, :-1, :].contiguous().float()
                shift_labels = lbl[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
            if not torch.isfinite(loss):
                nan_skips += 1
                continue
            scaler.scale(loss / cfg.grad_accum).backward()
            accum += 1
            is_last = epoch == cfg.epochs - 1 and pos == len(order) - 1
            if accum >= cfg.grad_accum or (is_last and accum > 0):
                if tier["use_scaler"]:
                    scaler.unscale_(opt)
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                if not math.isfinite(gnorm):
                    nan_skips += 1
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    accum = 0
                    continue
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                steps += 1
                accum = 0
                losses.append(float(loss.detach().item()))
                if cfg.save_every > 0 and steps % cfg.save_every == 0:
                    model.save_pretrained(output_dir / f"step_{steps}")

    model.save_pretrained(output_dir / "adapter_final")
    summary = {
        "base_model": cfg.base_model,
        "tier": tier,
        "phys_ctx": phys_ctx,
        "steps": steps,
        "nan_skips": nan_skips,
        "mean_loss": round(sum(losses) / max(1, len(losses)), 6),
        "config": asdict(cfg),
    }
    atomic_write_json(output_dir / "stage1_summary.json", summary)
    write_sha256sums(output_dir)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab GPU Stage 1 Base Gaming Trunk SFT trainer.")
    parser.add_argument("--base-model", default=BASE_MODEL_ID)
    parser.add_argument("--train-jsonl", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-seq-len", type=int, default=0)
    parser.add_argument("--think-budget", type=int, default=None)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=float, default=64.0)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg = SftStage1Config(
        base_model=args.base_model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lr=args.lr,
        grad_accum=args.grad_accum,
        epochs=args.epochs,
        save_every=args.save_every,
        max_seq_len=args.max_seq_len,
        think_budget=args.think_budget,
    )
    cfg.validate()
    manifest = verify_stage1_manifest(args.manifest, cfg=cfg)
    rows = read_jsonl_any(args.train_jsonl)
    checked_tok = verify_dataset_no_tool_response_mask(rows)

    if args.dry_run:
        demo_ctx = compute_physical_context_limit(
            {
                "text_config": {
                    "num_hidden_layers": 35,
                    "num_kv_shared_layers": 20,
                    "num_key_value_heads": 1,
                    "head_dim": 256,
                    "max_position_embeddings": 131072,
                    "layer_types": ["sliding_attention"] * 12 + ["full_attention"] * 3,
                }
            },
            free_vram_bytes=32 * 1024**3,
            kv_quant="bf16",
        )
        print(
            json.dumps(
                {
                    "status": "DRY_RUN_OK",
                    "rows": len(rows),
                    "pretokenized_checked": checked_tok,
                    "anchor_frac": manifest.get("anchor_frac"),
                    "auto_physics_ctx_example": demo_ctx,
                    "config": asdict(cfg),
                },
                indent=2,
            )
        )
        return 0

    assert_no_local_metal_policy_run(args.device)
    summary = _train_colab_gpu(cfg, rows, args.output_dir, args.device)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
