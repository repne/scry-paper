from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from scry.models.pairwise_ce import PairwiseCEModel
from scry.models.scry_model import ScryModel
from scry.models.tokens import collate_packed_pools
from scry.train.schedule import (
    assert_constant_k,
    iter_deterministic_batches,
    per_step_permutation_rng,
    schedule_fingerprint,
)


def seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 1
    micro_batch_size: int = 1
    grad_accum_steps: int = 8
    lr_backbone: float = 2e-5
    lr_head: float = 1e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.05
    max_grad_norm: float = 1.0
    margin: float = 1.0
    margin_weight: float = 0.5
    member_bce_weight: float = 0.5
    suff_weight: float = 1.0
    span_weight: float = 0.5
    span_pos_weight: float = 20.0
    ablation_1a_weight: float = 0.5
    log_every: int = 25
    save_every: int = 0
    max_steps: Optional[int] = None
    expected_k: int = 20
    pair_batch_size: int = 20


def _build_param_groups(
    backbone_module: nn.Module,
    head_modules: Sequence[nn.Module] | Sequence[nn.Parameter],
    lr_backbone: float,
    lr_head: float,
    weight_decay: float,
) -> List[Dict[str, Any]]:
    head_param_ids = set()
    head_decay: List[nn.Parameter] = []
    head_nodecay: List[nn.Parameter] = []

    for hm in head_modules:
        if isinstance(hm, nn.Parameter):
            if hm.requires_grad and id(hm) not in head_param_ids:
                head_param_ids.add(id(hm))
                head_nodecay.append(hm)
        else:
            for name, p in hm.named_parameters():
                if not p.requires_grad or id(p) in head_param_ids:
                    continue
                head_param_ids.add(id(p))
                if p.ndim <= 1 or "bias" in name or "norm" in name:
                    head_nodecay.append(p)
                else:
                    head_decay.append(p)

    bb_decay: List[nn.Parameter] = []
    bb_nodecay: List[nn.Parameter] = []
    seen_bb = set()
    for name, p in backbone_module.named_parameters():
        if not p.requires_grad or id(p) in head_param_ids or id(p) in seen_bb:
            continue
        seen_bb.add(id(p))
        if p.ndim <= 1 or "bias" in name or "norm" in name:
            bb_nodecay.append(p)
        else:
            bb_decay.append(p)

    groups: List[Dict[str, Any]] = []
    if bb_decay:
        groups.append({"params": bb_decay, "lr": float(lr_backbone), "weight_decay": float(weight_decay), "name": "bb_decay"})
    if bb_nodecay:
        groups.append({"params": bb_nodecay, "lr": float(lr_backbone), "weight_decay": 0.0, "name": "bb_nodecay"})
    if head_decay:
        groups.append({"params": head_decay, "lr": float(lr_head), "weight_decay": float(weight_decay), "name": "head_decay"})
    if head_nodecay:
        groups.append({"params": head_nodecay, "lr": float(lr_head), "weight_decay": 0.0, "name": "head_nodecay"})
    return groups


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float) -> float:
    if total_steps <= 1:
        return 1.0
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _param_grad_norm(params: Sequence[nn.Parameter]) -> float:
    sq = 0.0
    for p in params:
        if p.grad is not None:
            val = float(p.grad.detach().float().norm().item())
            sq += val * val
    return math.sqrt(sq)


def _peak_vram_gb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))
    return 0.0


def train_scry(
    model: ScryModel,
    train_items: Sequence[Dict[str, Any]],
    output_dir: str | Path,
    cfg: TrainConfig,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    seed_everything(cfg.seed)
    assert_constant_k(train_items, expected_k=cfg.expected_k)
    assert not getattr(model.backbone, "gradient_checkpointing", False), (
        "Gradient checkpointing must remain disabled for Scry training"
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = model.device
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)

    sched_sha = schedule_fingerprint(
        train_items, seed=cfg.seed, epochs=cfg.epochs, batch_size=cfg.micro_batch_size
    )
    micro_steps_per_epoch = math.ceil(len(train_items) / max(1, cfg.micro_batch_size))
    total_micro_steps = micro_steps_per_epoch * cfg.epochs
    total_opt_steps = math.ceil(total_micro_steps / max(1, cfg.grad_accum_steps))
    if cfg.max_steps is not None:
        total_opt_steps = min(total_opt_steps, int(cfg.max_steps))
    warmup_steps = int(round(total_opt_steps * cfg.warmup_ratio))

    param_groups = _build_param_groups(
        backbone_module=model.backbone,
        head_modules=[model.heads],
        lr_backbone=cfg.lr_backbone,
        lr_head=cfg.lr_head,
        weight_decay=cfg.weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _cosine_lr_multiplier(s, total_opt_steps, warmup_steps, cfg.min_lr_ratio),
    )

    loss_kwargs = {
        "margin": cfg.margin,
        "margin_weight": cfg.margin_weight,
        "member_bce_weight": cfg.member_bce_weight,
        "suff_weight": cfg.suff_weight,
        "span_weight": cfg.span_weight,
        "span_pos_weight": cfg.span_pos_weight,
        "ablation_1a_weight": cfg.ablation_1a_weight,
    }

    model.train()
    optimizer.zero_grad(set_to_none=True)

    metrics_path = out_dir / "train_metrics.jsonl"
    t_start = time.perf_counter()
    global_micro = 0
    opt_step = 0
    accum_count = 0
    accum_metrics: Dict[str, float] = {
        "loss": 0.0,
        "loss_head1": 0.0,
        "loss_head2": 0.0,
        "loss_head3": 0.0,
        "loss_ablation_1a": 0.0,
    }
    last_log_record: Dict[str, Any] = {}
    layers = model.backbone.layers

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
            packed_pools = [
                model.packer.pack_training_item(it, rng=perm_rng, permute=True)
                for it in batch_items
            ]
            batch = collate_packed_pools(packed_pools, pad_token_id=model.pad_token_id)

            out = model(
                input_ids=batch["input_ids"].to(dev),
                attention_mask=batch["attention_mask"].to(dev),
                cand_token_mask=batch["cand_token_mask"].to(dev),
                tail_positions=batch["tail_positions"].to(dev),
                cand_spans=batch["cand_spans"],
                cand_valid_mask=batch["cand_valid_mask"].to(dev),
                token_to_cand=batch["token_to_cand"].to(dev),
                query_starts=batch["query_starts"].to(dev),
                gold_mask=batch["gold_mask"].to(dev),
                gold_hop_orders=batch["gold_hop_orders"],
                sufficient=batch["sufficient"].to(dev),
                bridge_token_labels=batch["bridge_token_labels"].to(dev),
                has_bridge_span=batch["has_bridge_span"].to(dev),
                order_mode=batch["order_mode"],
                loss_kwargs=loss_kwargs,
            )

            scaled_loss = out["loss"] / float(max(1, cfg.grad_accum_steps))
            scaled_loss.backward()

            for k in accum_metrics:
                accum_metrics[k] += float(out[k].detach().cpu().item())
            accum_count += 1
            global_micro += 1

            is_last_micro = global_micro == total_micro_steps
            if accum_count >= cfg.grad_accum_steps or is_last_micro:
                if accum_count < cfg.grad_accum_steps and accum_count > 0:
                    # Rescale gradients when the final micro-batch window is shorter than grad_accum_steps.
                    scale_fix = float(cfg.grad_accum_steps) / float(accum_count)
                    for group in optimizer.param_groups:
                        for p in group["params"]:
                            if p.grad is not None:
                                p.grad.mul_(scale_fix)

                grad_norm_w = _param_grad_norm([model.heads.w])
                grad_norm_span = _param_grad_norm([model.heads.span_log_scale, model.heads.span_bias])
                grad_norm_l0 = _param_grad_norm(list(layers[0].parameters()))
                grad_norm_last = _param_grad_norm(list(layers[-1].parameters()))
                grad_norm_total = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.max_grad_norm)).item()
                )

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                avg_rec = {k: v / float(max(1, accum_count)) for k, v in accum_metrics.items()}
                accum_metrics = {k: 0.0 for k in accum_metrics}
                accum_count = 0

                if opt_step == 1 or (cfg.log_every > 0 and opt_step % cfg.log_every == 0) or opt_step == total_opt_steps:
                    rec = {
                        "step": opt_step,
                        "total_steps": total_opt_steps,
                        "epoch": epoch,
                        **avg_rec,
                        "grad_norm_total": grad_norm_total,
                        "grad_norm_w": grad_norm_w,
                        "grad_norm_span": grad_norm_span,
                        "grad_norm_l0": grad_norm_l0,
                        "grad_norm_last": grad_norm_last,
                        "lr_backbone": float(optimizer.param_groups[0]["lr"]),
                        "lr_head": float(optimizer.param_groups[-1]["lr"]),
                        "peak_vram_gb": _peak_vram_gb(dev),
                        "elapsed_s": float(time.perf_counter() - t_start),
                    }
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    last_log_record = rec

                if cfg.save_every > 0 and opt_step % cfg.save_every == 0:
                    model.save_checkpoint(out_dir / f"ckpt_step_{opt_step}")

                if cfg.max_steps is not None and opt_step >= int(cfg.max_steps):
                    break

    ckpt_dir = model.save_checkpoint(
        out_dir / "final",
        extra_meta={
            "seed": cfg.seed,
            "schedule_sha256": sched_sha,
            **(extra_meta or {}),
        },
    )

    summary = {
        "model_type": "scry",
        "model_id": model.config.model_id,
        "order_mode": model.config.order_mode,
        "ablation_1a_layer_staged": model.config.ablation_1a_layer_staged,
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
        "checkpoint_dir": str(ckpt_dir),
        **(extra_meta or {}),
    }
    with open(out_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def train_pairwise_ce(
    model: PairwiseCEModel,
    train_items: Sequence[Dict[str, Any]],
    output_dir: str | Path,
    cfg: TrainConfig,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    seed_everything(cfg.seed)
    assert_constant_k(train_items, expected_k=cfg.expected_k)
    assert not getattr(model.backbone, "gradient_checkpointing", False), (
        "Gradient checkpointing must remain OFF for Pairwise-CE parity"
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = model.device
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)

    sched_sha = schedule_fingerprint(
        train_items, seed=cfg.seed, epochs=cfg.epochs, batch_size=cfg.micro_batch_size
    )
    micro_steps_per_epoch = math.ceil(len(train_items) / max(1, cfg.micro_batch_size))
    total_micro_steps = micro_steps_per_epoch * cfg.epochs
    total_opt_steps = math.ceil(total_micro_steps / max(1, cfg.grad_accum_steps))
    if cfg.max_steps is not None:
        total_opt_steps = min(total_opt_steps, int(cfg.max_steps))
    warmup_steps = int(round(total_opt_steps * cfg.warmup_ratio))

    param_groups = _build_param_groups(
        backbone_module=model.backbone,
        head_modules=[model.score_head, model.alpha_0, model.alpha_1, model.beta_0],
        lr_backbone=cfg.lr_backbone,
        lr_head=cfg.lr_head,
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
    accum_metrics: Dict[str, float] = {
        "loss": 0.0,
        "loss_listnet": 0.0,
        "loss_margin": 0.0,
        "loss_member": 0.0,
    }
    last_log_record: Dict[str, Any] = {}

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

            out = model.forward_pool_batch(
                items=batch_items,
                pair_batch_size=cfg.pair_batch_size,
                margin=cfg.margin,
                margin_weight=cfg.margin_weight,
                member_bce_weight=cfg.member_bce_weight,
            )

            scaled_loss = out["loss"] / float(max(1, cfg.grad_accum_steps))
            scaled_loss.backward()

            for k in accum_metrics:
                accum_metrics[k] += float(out[k].detach().cpu().item())
            accum_count += 1
            global_micro += 1

            is_last_micro = global_micro == total_micro_steps
            if accum_count >= cfg.grad_accum_steps or is_last_micro:
                if accum_count < cfg.grad_accum_steps and accum_count > 0:
                    # Rescale gradients when the final micro-batch window is shorter than grad_accum_steps.
                    scale_fix = float(cfg.grad_accum_steps) / float(accum_count)
                    for group in optimizer.param_groups:
                        for p in group["params"]:
                            if p.grad is not None:
                                p.grad.mul_(scale_fix)

                grad_norm_total = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.max_grad_norm)).item()
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                avg_rec = {k: v / float(max(1, accum_count)) for k, v in accum_metrics.items()}
                accum_metrics = {k: 0.0 for k in accum_metrics}
                accum_count = 0

                if opt_step == 1 or (cfg.log_every > 0 and opt_step % cfg.log_every == 0) or opt_step == total_opt_steps:
                    rec = {
                        "step": opt_step,
                        "total_steps": total_opt_steps,
                        "epoch": epoch,
                        **avg_rec,
                        "grad_norm_total": grad_norm_total,
                        "lr_backbone": float(optimizer.param_groups[0]["lr"]),
                        "lr_head": float(optimizer.param_groups[-1]["lr"]),
                        "peak_vram_gb": _peak_vram_gb(dev),
                        "elapsed_s": float(time.perf_counter() - t_start),
                    }
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    last_log_record = rec

                if cfg.save_every > 0 and opt_step % cfg.save_every == 0:
                    model.save_checkpoint(out_dir / f"ckpt_step_{opt_step}")

                if cfg.max_steps is not None and opt_step >= int(cfg.max_steps):
                    break

    ckpt_dir = model.save_checkpoint(
        out_dir / "final",
        extra_meta={
            "seed": cfg.seed,
            "schedule_sha256": sched_sha,
            **(extra_meta or {}),
        },
    )

    summary = {
        "model_type": "pairwise_ce",
        "model_id": model.config.model_id,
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
        "checkpoint_dir": str(ckpt_dir),
        **(extra_meta or {}),
    }
    with open(out_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
