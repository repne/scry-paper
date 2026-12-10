#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scry.data.code_locks import (
    assert_no_excluded_train_repos,
    assert_pool_stage2_locks,
)
from scry.data.locks import assert_pool_no_reserve_half2
from scry.data.pools import build_controlled_sufficiency_eval_pool, load_musique_pools
from scry.data.stage2_code import (
    alias_pool_paths,
    build_ast_docstring_def_pairs,
    load_repobench_r_train,
)
from scry.models.pairwise_ce import PairwiseCEConfig, PairwiseCEModel
from scry.models.scry_model import ScryConfig, ScryModel
from scry.models.tokens import VALID_ORDER_MODES, collate_packed_pools
from scry.train.calibration import calibrate_pairwise_ce_on_id_dev, calibrate_scry_on_id_dev
from scry.train.schedule import (
    assert_constant_k,
    iter_deterministic_batches,
    load_stage1_training_schedule,
    per_step_permutation_rng,
    schedule_fingerprint,
)
from scry.train.trainer import (
    TrainConfig,
    _build_param_groups,
    _cosine_lr_multiplier,
    _param_grad_norm,
    _peak_vram_gb,
    seed_everything,
)

CODE_DATASET_HINTS = ("repobench", "ast_docstring", "swebench", "code")

CANONICAL_STAGE2_ORDER_MODE = "query_prefix_repeat"
DEFAULT_STAGE2_SCRY_INIT = "results/stage1/scry_0.8b_qrepeat_seed42/final"
DEFAULT_STAGE2_PAIRWISE_INIT = "results/stage1/pairwise_ce_0.8b_seed42/final"
STAGE2_CALIBRATION_POLICY = "zero_2wiki_id_musique_platt_and_bayes_pi025"


def validate_stage2_scry_order_mode(model: ScryModel, expected_order_mode: str) -> None:
    actual = str(model.config.order_mode)
    expected = str(expected_order_mode)
    if actual != expected:
        raise ValueError(
            f"Stage-2 order_mode mismatch: loaded checkpoint has order_mode={actual!r}, "
            f"expected {expected!r}. Canonical Stage-2 warm-start is {DEFAULT_STAGE2_SCRY_INIT!r} "
            f"with order_mode={CANONICAL_STAGE2_ORDER_MODE!r}."
        )


def assert_zero_hotpot_and_2wiki_in_stage2_items(
    items: Sequence[Dict[str, Any]],
    allow_hotpot: bool = False,
) -> None:
    for idx, it in enumerate(items):
        ds = str(it.get("dataset", "")).lower()
        if "2wiki" in ds:
            raise ValueError(
                f"Forbidden 2Wiki item at index {idx} (dataset={ds!r}, item_id={it.get('item_id')!r}) "
                "in Stage-2 training schedule!"
            )
        if (not allow_hotpot) and ("hotpot" in ds):
            raise ValueError(
                f"Forbidden HotpotQA item at index {idx} (dataset={ds!r}, item_id={it.get('item_id')!r}) "
                "in canonical Stage-2 schedule (--mix-hotpot-20k must remain OFF for zero-shot OOD reserve_half2)."
            )


def resolve_stage2_init_checkpoint(model_type: str, init_checkpoint: Optional[str]) -> Optional[str]:
    if init_checkpoint is None:
        return None
    if str(init_checkpoint).strip().lower() == "canonical":
        return DEFAULT_STAGE2_SCRY_INIT if model_type == "scry" else DEFAULT_STAGE2_PAIRWISE_INIT
    return str(init_checkpoint)


@dataclass
class Stage2TrainConfig(TrainConfig):
    path_dropout_prob: float = 0.4


def is_code_pool_item(item: Dict[str, Any]) -> bool:
    ds = str(item.get("dataset", "")).lower()
    if any(tok in ds for tok in CODE_DATASET_HINTS):
        return True
    meta = item.get("meta") or {}
    if str(meta.get("domain", "")).lower() == "code":
        return True
    if meta.get("repo_name") or meta.get("file_path"):
        return True
    return False


def permute_pool_item(item: Dict[str, Any], rng: random.Random) -> Tuple[Dict[str, Any], List[int]]:
    cands = item["candidates"]
    k = len(cands)
    perm = list(range(k))
    if k > 1:
        rng.shuffle(perm)
    inv_perm = [0] * k
    for new_i, orig_i in enumerate(perm):
        inv_perm[orig_i] = new_i

    out = copy.deepcopy(item)
    out["candidates"] = [copy.deepcopy(cands[orig_i]) for orig_i in perm]
    out["gold_indices"] = sorted(inv_perm[int(g)] for g in item.get("gold_indices", []) if 0 <= int(g) < k)
    out["gold_hop_order"] = [
        inv_perm[int(g)] for g in (item.get("gold_hop_order") or []) if 0 <= int(g) < k
    ]
    remapped_spans: List[Dict[str, Any]] = []
    for sp in item.get("bridge_spans") or []:
        orig_c = int(sp.get("cand_idx", -1))
        if 0 <= orig_c < k:
            sp_c = dict(sp)
            sp_c["cand_idx"] = inv_perm[orig_c]
            remapped_spans.append(sp_c)
    out["bridge_spans"] = remapped_spans
    return out, perm


def prepare_stage2_training_item(
    item: Dict[str, Any],
    rng: random.Random,
    permute: bool = True,
    path_dropout_prob: float = 0.4,
) -> Tuple[Dict[str, Any], bool]:
    if permute:
        proc, _ = permute_pool_item(item, rng)
    else:
        proc = copy.deepcopy(item)

    applied_dropout = False
    p_drop = float(path_dropout_prob)
    if p_drop > 0.0 and is_code_pool_item(proc):
        if p_drop >= 1.0 or rng.random() < p_drop:
            proc = alias_pool_paths(proc)
            applied_dropout = True
    return proc, applied_dropout


def build_stage2_unified_schedule(
    seed: int = 42,
    qa_max_items: Optional[int] = 10000,
    repobench_max_items: int = 8000,
    ast_n_items: int = 2000,
    mix_hotpot_20k: bool = False,
    target_k: int = 20,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    qa_items = load_stage1_training_schedule(
        seed=seed, mix_hotpot_20k=mix_hotpot_20k, expected_k=target_k
    )
    if qa_max_items is not None and qa_max_items < len(qa_items):
        qa_rng = random.Random(int(seed) + 777)
        qa_idxs = list(range(len(qa_items)))
        qa_rng.shuffle(qa_idxs)
        qa_items = [qa_items[i] for i in qa_idxs[: int(qa_max_items)]]

    rb_items = load_repobench_r_train(max_items=int(repobench_max_items), seed=seed, target_k=target_k)
    ast_items = build_ast_docstring_def_pairs(n_items=int(ast_n_items), seed=seed, target_k=target_k)
    code_items = list(rb_items) + list(ast_items)

    assert_no_excluded_train_repos(code_items, context=f"stage2_train_code_seed{seed}")
    combined = list(qa_items) + code_items
    assert_zero_hotpot_and_2wiki_in_stage2_items(combined, allow_hotpot=bool(mix_hotpot_20k))
    assert_pool_stage2_locks(combined, context=f"stage2_unified_schedule_seed{seed}")
    assert_constant_k(combined, expected_k=target_k)

    rng = random.Random(int(seed) * 31337 + 17)
    rng.shuffle(combined)

    meta = {
        "n_qa": len(qa_items),
        "n_repobench_r": len(rb_items),
        "n_ast_pairs": len(ast_items),
        "n_total": len(combined),
        "target_k": int(target_k),
        "seed": int(seed),
    }
    return combined, meta


def train_stage2_scry(
    model: ScryModel,
    train_items: Sequence[Dict[str, Any]],
    output_dir: str | Path,
    cfg: Stage2TrainConfig,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    seed_everything(cfg.seed)
    assert_pool_stage2_locks(train_items, context="train_stage2_scry")
    code_only = [it for it in train_items if is_code_pool_item(it)]
    if code_only:
        assert_no_excluded_train_repos(code_only, context="train_stage2_scry_code")
    assert_constant_k(train_items, expected_k=cfg.expected_k)
    assert not getattr(model.backbone, "gradient_checkpointing", False), (
        "Gradient checkpointing must remain OFF for Scry training"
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
    n_code_seen = 0
    n_path_dropped = 0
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

            step_rng = per_step_permutation_rng(cfg.seed, epoch, global_micro)
            packed_pools = []
            for it in batch_items:
                if is_code_pool_item(it):
                    n_code_seen += 1
                proc_it, dropped = prepare_stage2_training_item(
                    it, rng=step_rng, permute=True, path_dropout_prob=cfg.path_dropout_prob
                )
                if dropped:
                    n_path_dropped += 1
                packed_pools.append(model.packer.pack_training_item(proc_it, permute=False))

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

            (out["loss"] / float(max(1, cfg.grad_accum_steps))).backward()
            for k in accum_metrics:
                accum_metrics[k] += float(out[k].detach().cpu().item())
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
                        "path_dropout_frac": float(n_path_dropped / max(1, n_code_seen)),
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
            "stage": "stage2_qa_code",
            "seed": cfg.seed,
            "schedule_sha256": sched_sha,
            "path_dropout_prob": cfg.path_dropout_prob,
            **(extra_meta or {}),
        },
    )

    summary = {
        "stage": "stage2_qa_code",
        "model_type": "scry",
        "model_id": model.config.model_id,
        "order_mode": model.config.order_mode,
        "seed": cfg.seed,
        "n_train_items": len(train_items),
        "n_code_seen": n_code_seen,
        "n_path_dropped": n_path_dropped,
        "path_dropout_prob": cfg.path_dropout_prob,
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


def train_stage2_pairwise_ce(
    model: PairwiseCEModel,
    train_items: Sequence[Dict[str, Any]],
    output_dir: str | Path,
    cfg: Stage2TrainConfig,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    seed_everything(cfg.seed)
    assert_pool_stage2_locks(train_items, context="train_stage2_pairwise_ce")
    code_only = [it for it in train_items if is_code_pool_item(it)]
    if code_only:
        assert_no_excluded_train_repos(code_only, context="train_stage2_pairwise_ce_code")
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
    n_code_seen = 0
    n_path_dropped = 0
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

            step_rng = per_step_permutation_rng(cfg.seed, epoch, global_micro)
            proc_batch: List[Dict[str, Any]] = []
            for it in batch_items:
                if is_code_pool_item(it):
                    n_code_seen += 1
                proc_it, dropped = prepare_stage2_training_item(
                    it, rng=step_rng, permute=True, path_dropout_prob=cfg.path_dropout_prob
                )
                if dropped:
                    n_path_dropped += 1
                proc_batch.append(proc_it)

            out = model.forward_pool_batch(
                items=proc_batch,
                pair_batch_size=cfg.pair_batch_size,
                margin=cfg.margin,
                margin_weight=cfg.margin_weight,
                member_bce_weight=cfg.member_bce_weight,
            )

            (out["loss"] / float(max(1, cfg.grad_accum_steps))).backward()
            for k in accum_metrics:
                accum_metrics[k] += float(out[k].detach().cpu().item())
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
                        "path_dropout_frac": float(n_path_dropped / max(1, n_code_seen)),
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
            "stage": "stage2_qa_code",
            "seed": cfg.seed,
            "schedule_sha256": sched_sha,
            "path_dropout_prob": cfg.path_dropout_prob,
            **(extra_meta or {}),
        },
    )

    summary = {
        "stage": "stage2_qa_code",
        "model_type": "pairwise_ce",
        "model_id": model.config.model_id,
        "seed": cfg.seed,
        "n_train_items": len(train_items),
        "n_code_seen": n_code_seen,
        "n_path_dropped": n_path_dropped,
        "path_dropout_prob": cfg.path_dropout_prob,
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage-2 Unified QA + Code trainer for Scry-0.8B and matched Pairwise-CE-0.8B."
    )
    p.add_argument("--model-type", type=str, required=True, choices=["scry", "pairwise_ce"])
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-0.8B")
    p.add_argument(
        "--init-checkpoint",
        type=str,
        default=None,
        help=(
            "Optional Stage-1 checkpoint dir to warm-start from (pass 'canonical' for "
            f"{DEFAULT_STAGE2_SCRY_INIT} / {DEFAULT_STAGE2_PAIRWISE_INIT})."
        ),
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument(
        "--order-mode",
        type=str,
        default=CANONICAL_STAGE2_ORDER_MODE,
        choices=list(VALID_ORDER_MODES),
        help=f"Candidate order-invariance mode (canonical Stage-2 default: {CANONICAL_STAGE2_ORDER_MODE}).",
    )
    p.add_argument("--ablation-1a-layer-staged", action="store_true")
    p.add_argument("--qa-max-items", type=int, default=10000)
    p.add_argument("--repobench-max-items", type=int, default=8000)
    p.add_argument("--ast-n-items", type=int, default=2000)
    p.add_argument(
        "--mix-hotpot-20k",
        action="store_true",
        help="Non-canonical ablation flag (MUST remain OFF for Stage-2/3 to preserve ~3.8%%-overlap zero-shot reserve_half2).",
    )
    p.add_argument(
        "--allow-hotpot-mix-ablation",
        action="store_true",
        help="Explicit opt-in required if --mix-hotpot-20k is intentionally enabled for a non-canonical ablation.",
    )
    p.add_argument(
        "--path-dropout-prob",
        type=float,
        default=0.4,
        help="Probability of slot-aliasing code candidate headers (mod_01.py..mod_K.py) during training.",
    )
    p.add_argument("--attn-implementation", type=str, default="sdpa")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--pair-batch-size", type=int, default=20)
    p.add_argument("--lr-backbone", type=float, default=1e-5)
    p.add_argument("--lr-head", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-cand-tokens", type=int, default=256)
    p.add_argument("--max-query-tokens", type=int, default=512)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--no-calibrate-id-dev", action="store_true")
    p.add_argument("--cal-max-items", type=int, default=None)
    return p


def apply_stage2_token_limits(
    model: Any,
    max_query_tokens: int = 512,
    max_cand_tokens: int = 256,
) -> None:
    mq = int(max_query_tokens)
    mc = int(max_cand_tokens)
    model.config.max_query_tokens = mq
    model.config.max_cand_tokens = mc
    if hasattr(model, "packer") and model.packer is not None:
        model.packer.max_query_tokens = mq
        model.packer.max_cand_tokens = mc


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mix_hotpot_20k and not args.allow_hotpot_mix_ablation:
        raise ValueError(
            "Stage-2/Stage-3 training is locked to strictly MuSiQue + Code (--mix-hotpot-20k OFF) "
            "to preserve ~3.8%-title-overlap zero-shot OOD purity on sealed reserve_half2. "
            "Pass --allow-hotpot-mix-ablation ONLY for an explicit non-canonical ablation."
        )

    init_ckpt = resolve_stage2_init_checkpoint(args.model_type, args.init_checkpoint)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    device = torch.device(args.device)

    train_items, sched_meta = build_stage2_unified_schedule(
        seed=args.seed,
        qa_max_items=args.qa_max_items,
        repobench_max_items=args.repobench_max_items,
        ast_n_items=args.ast_n_items,
        mix_hotpot_20k=args.mix_hotpot_20k,
        target_k=20,
    )

    train_cfg = Stage2TrainConfig(
        seed=args.seed,
        epochs=args.epochs,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr_backbone=args.lr_backbone,
        lr_head=args.lr_head,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        log_every=args.log_every,
        save_every=args.save_every,
        max_steps=args.max_steps,
        expected_k=20,
        pair_batch_size=args.pair_batch_size,
        path_dropout_prob=args.path_dropout_prob,
    )

    out_dir = Path(args.output_dir)
    if args.model_type == "scry":
        if init_ckpt:
            model: Any = ScryModel.from_checkpoint(init_ckpt, dtype=dtype, device=device)
            validate_stage2_scry_order_mode(model, expected_order_mode=args.order_mode)
            apply_stage2_token_limits(
                model,
                max_query_tokens=args.max_query_tokens,
                max_cand_tokens=args.max_cand_tokens,
            )
        else:
            scry_cfg = ScryConfig(
                model_id=args.model_id,
                order_mode=args.order_mode,
                ablation_1a_layer_staged=args.ablation_1a_layer_staged,
                max_cand_tokens=args.max_cand_tokens,
                max_query_tokens=args.max_query_tokens,
                attn_implementation=args.attn_implementation,
            )
            model = ScryModel.from_pretrained(scry_cfg, dtype=dtype, device=device)
            apply_stage2_token_limits(
                model,
                max_query_tokens=args.max_query_tokens,
                max_cand_tokens=args.max_cand_tokens,
            )
        summary = train_stage2_scry(
            model=model,
            train_items=train_items,
            output_dir=out_dir,
            cfg=train_cfg,
            extra_meta={
                "schedule_meta": sched_meta,
                "init_checkpoint": init_ckpt,
                "mix_hotpot_20k": bool(args.mix_hotpot_20k),
                "calibration_policy": STAGE2_CALIBRATION_POLICY,
            },
        )
        if not args.no_calibrate_id_dev:
            msq_dev = load_musique_pools(split="validation", seed=42, target_k=20)
            assert_pool_no_reserve_half2(msq_dev, context="stage2_id_cal_msq_dev")
            msq_suff = build_controlled_sufficiency_eval_pool(msq_dev, seed=12345, target_k=20)
            cal = calibrate_scry_on_id_dev(model, msq_dev, msq_suff, max_items=args.cal_max_items)
            cal["calibration_policy"] = STAGE2_CALIBRATION_POLICY
            cal["zero_2wiki_calibration"] = True
            tau_id = float(model.heads.tau_stop.detach().cpu().item())
            tau_id_clip = min(max(tau_id, 1e-6), 1.0 - 1e-6)
            cal["bayes_prior_pi025_tau_stop_equiv"] = float(
                1.0 / (1.0 + math.exp(-(math.log(tau_id_clip / (1.0 - tau_id_clip)) + math.log(3.0))))
            )
            torch.save(model.heads.state_dict(), out_dir / "final" / "scry_heads.pt")
            for cal_path in (out_dir / "id_calibration.json", out_dir / "final" / "id_calibration.json"):
                with open(cal_path, "w", encoding="utf-8") as f:
                    json.dump(cal, f, indent=2)
            summary["id_calibration"] = cal
            with open(out_dir / "train_summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
    else:
        if init_ckpt:
            model = PairwiseCEModel.from_checkpoint(init_ckpt, dtype=dtype, device=device)
            apply_stage2_token_limits(
                model,
                max_query_tokens=args.max_query_tokens,
                max_cand_tokens=args.max_cand_tokens,
            )
        else:
            ce_cfg = PairwiseCEConfig(
                model_id=args.model_id,
                max_cand_tokens=args.max_cand_tokens,
                max_query_tokens=args.max_query_tokens,
                attn_implementation=args.attn_implementation,
            )
            model = PairwiseCEModel.from_pretrained(ce_cfg, dtype=dtype, device=device)
            apply_stage2_token_limits(
                model,
                max_query_tokens=args.max_query_tokens,
                max_cand_tokens=args.max_cand_tokens,
            )
        summary = train_stage2_pairwise_ce(
            model=model,
            train_items=train_items,
            output_dir=out_dir,
            cfg=train_cfg,
            extra_meta={
                "schedule_meta": sched_meta,
                "init_checkpoint": init_ckpt,
                "mix_hotpot_20k": bool(args.mix_hotpot_20k),
                "calibration_policy": STAGE2_CALIBRATION_POLICY,
            },
        )
        if not args.no_calibrate_id_dev:
            msq_dev = load_musique_pools(split="validation", seed=42, target_k=20)
            assert_pool_no_reserve_half2(msq_dev, context="stage2_id_cal_msq_dev_ce")
            cal = calibrate_pairwise_ce_on_id_dev(model, msq_dev, max_items=args.cal_max_items)
            head_state = {
                "score_head": model.score_head.state_dict(),
                "alpha_0": model.alpha_0.detach().cpu(),
                "alpha_1": model.alpha_1.detach().cpu(),
                "beta_0": model.beta_0.detach().cpu(),
                "tau_sel": model.tau_sel.detach().cpu(),
            }
            torch.save(head_state, out_dir / "final" / "pairwise_ce_head.pt")
            for cal_path in (out_dir / "id_calibration.json", out_dir / "final" / "id_calibration.json"):
                with open(cal_path, "w", encoding="utf-8") as f:
                    json.dump(cal, f, indent=2)
            summary["id_calibration"] = cal
            with open(out_dir / "train_summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
