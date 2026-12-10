from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from scry.data.code_locks import assert_pool_stage2_locks
from scry.models.decoded_sft import (
    DecodedSFTConfig,
    build_decoded_sft_training_example,
    get_chat_headers_safe,
)
from scry.models.tail_attention import ensure_qwen35_cpu_fallback, get_qwen35_text_backbone
from scry.train.schedule import (
    assert_constant_k,
    iter_deterministic_batches,
    per_step_permutation_rng,
    schedule_fingerprint,
)
from scry.train.trainer import (
    _build_param_groups,
    _cosine_lr_multiplier,
    _param_grad_norm,
    _peak_vram_gb,
    seed_everything,
)


@dataclass
class DecodedSFTTrainConfig:
    seed: int = 42
    epochs: int = 1
    micro_batch_size: int = 1
    grad_accum_steps: int = 8
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.05
    max_grad_norm: float = 1.0
    max_cand_tokens: int = 256
    max_query_tokens: int = 128
    max_new_tokens: int = 48
    expected_k: int = 20
    log_every: int = 25
    save_every: int = 0
    max_steps: Optional[int] = None


def collate_decoded_sft_batch(
    examples: Sequence[Dict[str, Any]],
    pad_token_id: int,
) -> Dict[str, torch.Tensor]:
    bsz = len(examples)
    max_len = max(len(ex["input_ids"]) for ex in examples)
    input_ids = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    for b, ex in enumerate(examples):
        seq_len = len(ex["input_ids"])
        input_ids[b, :seq_len] = torch.tensor(ex["input_ids"], dtype=torch.long)
        attention_mask[b, :seq_len] = 1
        labels[b, :seq_len] = torch.tensor(ex["labels"], dtype=torch.long)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def compute_masked_sft_ce_loss(
    lm: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[torch.Tensor, int]:
    backbone = get_qwen35_text_backbone(lm)
    lm_head = lm.get_output_embeddings()
    if lm_head is None:
        lm_head = getattr(lm, "lm_head")

    attn_arg = attention_mask if bool((attention_mask == 0).any()) else None
    out = backbone(
        input_ids=input_ids,
        attention_mask=attn_arg,
        use_cache=False,
        return_dict=True,
    )
    hidden = out.last_hidden_state
    shift_hidden = hidden[:, :-1, :]
    shift_labels = labels[:, 1:]

    valid_mask = shift_labels != -100
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        return hidden.sum() * 0.0, 0

    # Project lm_head only on supervised target tokens (~25 toks) to avoid a [B, L, 248320] FP32 logit tensor.
    sel_hidden = shift_hidden[valid_mask]
    sel_labels = shift_labels[valid_mask]
    sel_logits = lm_head(sel_hidden).float()
    loss = F.cross_entropy(sel_logits, sel_labels, reduction="mean")
    return loss, n_valid


def train_decoded_sft(
    model: nn.Module,
    tokenizer: Any,
    train_items: Sequence[Dict[str, Any]],
    output_dir: str | Path,
    cfg: DecodedSFTTrainConfig,
    model_cfg: DecodedSFTConfig,
    expected_schedule_sha_prefix: Optional[str] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ensure_qwen35_cpu_fallback()
    seed_everything(cfg.seed)

    assert_pool_stage2_locks(train_items, context="train_decoded_sft")
    assert_constant_k(train_items, expected_k=cfg.expected_k)

    if hasattr(model, "activation_checkpointing_disable"):
        model.activation_checkpointing_disable()
    elif hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    backbone = get_qwen35_text_backbone(model)
    if hasattr(backbone, "gradient_checkpointing"):
        backbone.gradient_checkpointing = False
    if hasattr(model, "config"):
        model.config.use_cache = False
    assert not getattr(backbone, "gradient_checkpointing", False), (
        "Gradient checkpointing must remain OFF for Decoded-SFT-0.8B parity"
    )

    sched_sha = schedule_fingerprint(
        train_items, seed=cfg.seed, epochs=cfg.epochs, batch_size=cfg.micro_batch_size
    )
    if expected_schedule_sha_prefix is not None and not sched_sha.startswith(expected_schedule_sha_prefix):
        raise ValueError(
            f"Schedule SHA-256 parity mismatch: got {sched_sha!r}, "
            f"expected prefix {expected_schedule_sha_prefix!r}!"
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = next(model.parameters()).device
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)

    pad_id = int(
        getattr(tokenizer, "pad_token_id", None)
        if getattr(tokenizer, "pad_token_id", None) is not None
        else (getattr(tokenizer, "eos_token_id", 0) or 0)
    )
    user_hdr, asst_hdr = get_chat_headers_safe(tokenizer, model_cfg.model_id)

    micro_steps_per_epoch = math.ceil(len(train_items) / max(1, cfg.micro_batch_size))
    total_micro_steps = micro_steps_per_epoch * cfg.epochs
    total_opt_steps = math.ceil(total_micro_steps / max(1, cfg.grad_accum_steps))
    if cfg.max_steps is not None:
        total_opt_steps = min(total_opt_steps, int(cfg.max_steps))
    warmup_steps = int(round(total_opt_steps * cfg.warmup_ratio))

    param_groups = _build_param_groups(
        backbone_module=model,
        head_modules=[],
        lr_backbone=cfg.lr,
        lr_head=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _cosine_lr_multiplier(s, total_opt_steps, warmup_steps, cfg.min_lr_ratio),
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)

    metrics_path = out_dir / "train_metrics.jsonl"
    t_start = time.perf_counter()
    global_micro = 0
    opt_step = 0
    accum_count = 0
    accum_loss = 0.0
    accum_target_toks = 0
    accum_prompt_toks = 0
    last_log_record: Dict[str, Any] = {}
    layers = backbone.layers

    with open(metrics_path, "w", encoding="utf-8") as log_f:
        for epoch, _step_in_epoch, batch_items in iter_deterministic_batches(
            train_items,
            seed=cfg.seed,
            epochs=cfg.epochs,
            batch_size=cfg.micro_batch_size,
            expected_k=cfg.expected_k,
        ):
            if cfg.max_steps is not None and opt_step >= int(cfg.max_steps):
                break

            perm_rng = per_step_permutation_rng(cfg.seed, epoch, global_micro)
            exs = [
                build_decoded_sft_training_example(
                    tok=tokenizer,
                    item=it,
                    rng=perm_rng,
                    permute=True,
                    model_id=model_cfg.model_id,
                    max_cand_tokens=cfg.max_cand_tokens,
                    max_query_tokens=cfg.max_query_tokens,
                    user_hdr=user_hdr,
                    asst_hdr=asst_hdr,
                )
                for it in batch_items
            ]
            batch = collate_decoded_sft_batch(exs, pad_token_id=pad_id)

            loss, n_valid = compute_masked_sft_ce_loss(
                lm=model,
                input_ids=batch["input_ids"].to(dev),
                attention_mask=batch["attention_mask"].to(dev),
                labels=batch["labels"].to(dev),
            )
            (loss / float(max(1, cfg.grad_accum_steps))).backward()

            accum_loss += float(loss.detach().cpu().item())
            accum_target_toks += int(n_valid)
            accum_prompt_toks += sum(int(e["prompt_len"]) for e in exs)
            accum_count += 1
            global_micro += 1

            is_last_micro = global_micro == total_micro_steps
            if accum_count >= cfg.grad_accum_steps or is_last_micro:
                if accum_count < cfg.grad_accum_steps and accum_count > 0:
                    scale_fix = float(cfg.grad_accum_steps) / float(accum_count)
                    for group in optimizer.param_groups:
                        for p in group["params"]:
                            if p.grad is not None:
                                p.grad.mul_(scale_fix)

                grad_norm_l0 = _param_grad_norm(list(layers[0].parameters()))
                grad_norm_last = _param_grad_norm(list(layers[-1].parameters()))
                grad_norm_total = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.max_grad_norm)).item()
                )

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                avg_loss = accum_loss / float(max(1, accum_count))
                avg_t_toks = accum_target_toks / float(max(1, accum_count))
                avg_p_toks = accum_prompt_toks / float(max(1, accum_count))
                accum_loss = 0.0
                accum_target_toks = 0
                accum_prompt_toks = 0
                accum_count = 0

                if (
                    opt_step == 1
                    or (cfg.log_every > 0 and opt_step % cfg.log_every == 0)
                    or opt_step == total_opt_steps
                ):
                    rec = {
                        "step": opt_step,
                        "total_steps": total_opt_steps,
                        "epoch": epoch,
                        "loss": avg_loss,
                        "avg_prompt_toks": avg_p_toks,
                        "avg_target_toks": avg_t_toks,
                        "grad_norm_total": grad_norm_total,
                        "grad_norm_l0": grad_norm_l0,
                        "grad_norm_last": grad_norm_last,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "peak_vram_gb": _peak_vram_gb(dev),
                        "elapsed_s": float(time.perf_counter() - t_start),
                    }
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    last_log_record = rec

                if cfg.save_every > 0 and opt_step % cfg.save_every == 0:
                    _save_decoded_sft_checkpoint(
                        model, tokenizer, model_cfg, out_dir / f"ckpt_step_{opt_step}"
                    )

                if cfg.max_steps is not None and opt_step >= int(cfg.max_steps):
                    break

    final_dir = _save_decoded_sft_checkpoint(
        model,
        tokenizer,
        model_cfg,
        out_dir / "final",
        extra_meta={
            "seed": cfg.seed,
            "schedule_sha256": sched_sha,
            **(extra_meta or {}),
        },
    )

    summary = {
        "model_type": "decoded_sft",
        "model_id": model_cfg.model_id,
        "seed": cfg.seed,
        "n_train_items": len(train_items),
        "expected_k": cfg.expected_k,
        "schedule_sha256": sched_sha,
        "opt_steps": opt_step,
        "micro_steps": global_micro,
        "peak_vram_gb": _peak_vram_gb(dev),
        "elapsed_s": float(time.perf_counter() - t_start),
        "last_log": last_log_record,
        "train_config": asdict(cfg),
        "model_config": asdict(model_cfg),
        "checkpoint_dir": str(final_dir),
        **(extra_meta or {}),
    }
    with open(out_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def _save_decoded_sft_checkpoint(
    model: nn.Module,
    tokenizer: Any,
    model_cfg: DecodedSFTConfig,
    save_dir: str | Path,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict = asdict(model_cfg)
    if extra_meta:
        cfg_dict["extra_meta"] = extra_meta
    with open(out_dir / "decoded_sft_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, indent=2)
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(out_dir / "model")
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(out_dir / "tokenizer")
    return out_dir
